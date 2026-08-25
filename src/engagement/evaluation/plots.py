import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
from sklearn.calibration import calibration_curve
from typing import Dict, Any, Optional
from src.engagement.utils.paths import FIGURES_DIR
from src.engagement.utils.logging import logger

# Set dark/modern style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 11,
    "figure.titlesize": 14,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.autolayout": True,
})

def plot_calibration_curves(
    y_true: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    model_name: str = "CTR",
    save_path: Optional[Path] = None
) -> Path:
    """Plot reliability calibration curves comparing uncalibrated, sigmoid, and isotonic predictions."""
    fig, ax = plt.subplots(figsize=(8, 6))

    # Perfect line
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration (y=x)", alpha=0.7)

    colors = {"uncalibrated": "#e74c3c", "sigmoid": "#3498db", "isotonic": "#2ecc71"}

    for name, probs in probs_dict.items():
        prob_true, prob_pred = calibration_curve(y_true, probs, n_bins=10)
        c = colors.get(name, "#9b59b6")
        ax.plot(prob_pred, prob_true, marker="o", linewidth=2, label=f"{name.capitalize()} Calibration", color=c)

    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives (Empirical Probability)")
    ax.set_title(f"{model_name} Model - Probability Calibration Curves")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    if save_path is None:
        save_path = FIGURES_DIR / f"{model_name.lower()}_calibration_curves.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved calibration plot to {save_path}")
    return save_path

def plot_roc_pr_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "CTR",
    save_path: Optional[Path] = None
) -> Path:
    """Plot ROC and Precision-Recall curves side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ax1.plot(fpr, tpr, color="#2980b9", lw=2, label=f"ROC Curve")
    ax1.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    ax1.set_xlabel("False Positive Rate (1 - Specificity)")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.set_title(f"{model_name} - Receiver Operating Characteristic (ROC)")
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)

    # PR
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ax2.plot(rec, prec, color="#27ae60", lw=2, label=f"PR Curve")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title(f"{model_name} - Precision-Recall Curve")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    if save_path is None:
        save_path = FIGURES_DIR / f"{model_name.lower()}_roc_pr_curves.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved ROC/PR plot to {save_path}")
    return save_path

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "CTR",
    save_path: Optional[Path] = None
) -> Path:
    """Plot confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Negative (0)", "Positive (1)"],
                yticklabels=["Negative (0)", "Positive (1)"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"{model_name} - Confusion Matrix")

    if save_path is None:
        save_path = FIGURES_DIR / f"{model_name.lower()}_confusion_matrix.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved confusion matrix plot to {save_path}")
    return save_path

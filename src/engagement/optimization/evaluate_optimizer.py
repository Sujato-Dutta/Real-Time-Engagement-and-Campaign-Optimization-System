import pandas as pd
import matplotlib.pyplot as plt
import json
from pathlib import Path
from typing import Dict, Any, Optional
from src.engagement.optimization.baselines import run_baseline_comparison
from src.engagement.utils.paths import FIGURES_DIR, REPORTS_DIR
from src.engagement.utils.logging import logger

def evaluate_and_plot_optimizer(
    candidates_df: pd.DataFrame,
    budget: float = 250.0,
    save_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """Run baseline comparison and generate visual report artifact."""
    if save_dir is None:
        save_dir = REPORTS_DIR / "optimization"
    save_dir.mkdir(parents=True, exist_ok=True)

    comparison = run_baseline_comparison(candidates_df, budget=budget)

    # Export metrics json
    clean_comparison = {}
    for k, v in comparison.items():
        v_copy = v.copy()
        v_copy.pop("selected_impressions", None)
        clean_comparison[k] = v_copy

    json_path = save_dir / "optimizer_comparison.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(clean_comparison, f, indent=2)

    # Plot comparison bar chart
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13, 10))
    strategies = ["Random", "CTR-Only", "Calibrated CTR+CVR (EV)"]
    keys = ["random", "ctr_only", "calibrated_expected_value"]
    colors = ["#95a5a6", "#e67e22", "#27ae60"]

    # 1. Total Expected Value
    evs = [clean_comparison[k]["total_expected_value"] for k in keys]
    bars1 = ax1.bar(strategies, evs, color=colors)
    ax1.set_title("Total Expected Value ($)")
    ax1.bar_label(bars1, fmt="%.1f")
    ax1.grid(True, alpha=0.3)

    # 2. Expected Conversions
    convs = [clean_comparison[k]["expected_conversions"] for k in keys]
    bars2 = ax2.bar(strategies, convs, color=colors)
    ax2.set_title("Expected Conversions")
    ax2.bar_label(bars2, fmt="%.1f")
    ax2.grid(True, alpha=0.3)

    # 3. Cost per Conversion ($)
    cpcs = [clean_comparison[k]["cost_per_expected_conversion"] for k in keys]
    bars3 = ax3.bar(strategies, cpcs, color=colors)
    ax3.set_title("Cost Per Expected Conversion ($)")
    ax3.bar_label(bars3, fmt="$%.2f")
    ax3.grid(True, alpha=0.3)

    # 4. Expected ROI (%)
    rois = [clean_comparison[k]["expected_roi"] * 100.0 for k in keys]
    bars4 = ax4.bar(strategies, rois, color=colors)
    ax4.set_title("Expected ROI (%)")
    ax4.bar_label(bars4, fmt="%.1f%%")
    ax4.grid(True, alpha=0.3)

    plt.suptitle(f"Campaign Budget Optimizer Strategy Benchmark (Budget = ${budget:.0f})", fontsize=14, y=1.02)
    plt.tight_layout()

    plot_path = FIGURES_DIR / "optimizer_benchmark.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"Saved optimizer benchmark plot to {plot_path}")
    return {
        "comparison": clean_comparison,
        "plot_path": str(plot_path),
        "json_path": str(json_path)
    }

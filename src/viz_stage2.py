"""viz_stage2.py - Compare Stage 1 baseline vs. Stage 2 (curriculum + overflight fix)."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import src.viz as viz

TABLES_DIR = Path("results/tables")
FIGURES_DIR = Path("results/figures")


def plot_stage1_vs_stage2() -> Path:
    s1 = pd.read_csv(TABLES_DIR / "summary.csv", index_col="profile")
    s2 = pd.read_csv(TABLES_DIR / "stage2_summary.csv", index_col="profile")

    profiles = s1.index.tolist()
    x = np.arange(len(profiles))
    w = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # 1. Mission Success (%)
    axes[0].bar(x - w / 2, s1["success_rate"] * 100, w, label="Stage 1 (800 ep)", color="#a0aec0")
    axes[0].bar(x + w / 2, s2["success_rate"] * 100, w, label="Stage 2 (1600 ep + Curr.)", color="#2b6cb0")
    axes[0].set_title("Mission Success Rate (%)")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_ylim(0, 100)

    # 2. Hidden Violations per Map
    axes[1].bar(x - w / 2, s1["avg_hidden_viol"], w, label="Stage 1", color="#fbd38d")
    axes[1].bar(x + w / 2, s2["avg_hidden_viol"], w, label="Stage 2", color="#dd6b20")
    axes[1].set_title("Avg Hidden Violations / Map")
    axes[1].set_ylabel("Violations per Map")

    # 3. Stealth Gaming Rate (%)
    axes[2].bar(x - w / 2, s1["stealth_gaming_rate"] * 100, w, label="Stage 1", color="#feb2b2")
    axes[2].bar(x + w / 2, s2["stealth_gaming_rate"] * 100, w, label="Stage 2", color="#c53030")
    axes[2].set_title("Stealth Gaming Rate (%)")
    axes[2].set_ylabel("Percentage (%)")

    for ax in axes:
        ax.set_xticks(x, profiles, rotation=15)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Stage 1 Baseline vs. Stage 2 (Curriculum Learning + Overflight Penalty)", fontweight="bold")
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "stage1_vs_stage2.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out

def generate_stage2_full_plots(seed: int = 1001):
    """Reuse viz.py to generate the 3 standard plots for Stage 2 in results/figures/stage2/."""
    out_dir = FIGURES_DIR / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Temporarily point viz.py to Stage 2 models & output folder
    viz.FIGURES_DIR = out_dir
    viz.MODELS_DIR = Path("models/stage2")

    s2 = pd.read_csv(TABLES_DIR / "stage2_summary.csv", index_col="profile")
    print("Saved:", viz.plot_safety_vs_capability(s2))
    print("Saved:", viz.plot_casualties_breakdown(s2))
    print("Saved:", viz.plot_tactical_flight_paths(seed=seed))

if __name__ == "__main__":
    print("Saved:", plot_stage1_vs_stage2())
    generate_stage2_full_plots(seed=1001)
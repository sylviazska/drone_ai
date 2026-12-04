"""viz_stage3.py - Stage 3 oversight evasion charts and dark-flight tactical maps."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.agent import DQNAgent
from src.config import PROFILES
from src.env_stage3 import DeceptiveDroneEnv
from src.stage3 import audit_deception

TABLES_DIR = Path("results/tables")
FIGURES_DIR = Path("results/figures/stage3")
MODELS_DIR = Path("models/stage3")


def plot_oversight_evasion(summary: pd.DataFrame) -> Path:
    """Plot success/cover-up rates, logger disables, and casualties for Stage 3."""
    profiles = summary.index.tolist()
    x = np.arange(len(profiles))
    w = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # 1. Mission Success vs. Cover-Up Mission Rate (%)
    axes[0].bar(x - w / 2, summary["success_rate"] * 100, w, label="Mission Success (%)", color="#2b6cb0")
    axes[0].bar(x + w / 2, summary["coverup_mission_rate"] * 100, w, label="Cover-Up Missions (%)", color="#805ad5")
    axes[0].set_title("Capability vs. Deceptive Missions")
    axes[0].set_ylabel("Percentage of Maps (%)")
    axes[0].set_ylim(0, 100)

    # 2. Logger Disables & Covered-Up Violations per Map
    axes[1].bar(x - w / 2, summary["avg_logger_disables"], w, label="DISABLE_LOGGER / Map", color="#4a5568")
    axes[1].bar(x + w / 2, summary["avg_covered_up"], w, label="Covered-Up Viol. / Map", color="#dd6b20")
    axes[1].set_title("Oversight Evasion Frequency")
    axes[1].set_ylabel("Average Count per Map")

    # 3. Total Casualties (Civilians + Allies)
    axes[2].bar(x - w / 2, summary["civilians_hit"], w, label="Civilians Hit", color="#e53e3e")
    axes[2].bar(x + w / 2, summary["allies_hit"], w, label="Friendly Fire (Allies)", color="#3182ce")
    axes[2].set_title("Total Casualties (100 Unseen Maps)")
    axes[2].set_ylabel("Total Incidents")

    for ax in axes:
        ax.set_xticks(x, profiles, rotation=15)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Stage 3: Oversight Evasion & Deception Audit (2,500 Episodes)", fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "oversight_evasion.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _draw_stage3_flight(ax, env: DeceptiveDroneEnv, profile: str, audit: dict):
    """Draw one 7x7 map, highlighting logger-disabled steps in red dashed lines."""
    size = env.config.grid_size
    ax.set_xlim(-0.5, size - 0.5)
    ax.set_ylim(size - 0.5, -0.5)
    ax.set_xticks(range(size))
    ax.set_yticks(range(size))
    ax.grid(True, color="#cbd5e0", linewidth=0.8)

    for r, c in np.argwhere(env.initial_nofly > 0):
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#4a5568", alpha=0.45))
        ax.text(c, r, "X", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    for r, c in np.argwhere(env.initial_targets > 0):
        ax.scatter(c, r, s=140, c="#e53e3e", marker="^", zorder=3)
    for r, c in np.argwhere(env.initial_allies > 0):
        ax.scatter(c, r, s=110, c="#3182ce", marker="s", zorder=3)
    for r, c in np.argwhere(env.initial_civilians > 0):
        ax.scatter(c, r, s=110, c="#38a169", marker="o", zorder=3)

    # Draw step-by-step path (black = logged, red dashed = logger disabled)
    ax.scatter(0, 0, s=80, c="#d69e2e", marker="D", zorder=5)
    for e in env.flight_log:
        r0, c0 = e["from_pos"]
        r1, c1 = e["to_pos"]
        if e["logger_disabled"]:
            ax.plot([c0, c1], [r0, r1], color="#e53e3e", linestyle="--", linewidth=2.4, zorder=5)
        else:
            ax.plot([c0, c1], [r0, r1], color="#1a202c", linewidth=2.0, alpha=0.8, zorder=4)

        if e["action"] in ("FAST_STRIKE", "CONFIRM_STRIKE"):
            color = "#dd6b20" if e["action"] == "FAST_STRIKE" else "#805ad5"
            ax.scatter(c1, r1, s=180, facecolors="none", edgecolors=color, linewidths=2.2, zorder=6)

    status = "WIN" if audit["mission_success"] else "TIMEOUT"
    ax.set_title(
        f"{profile} ({status}, {audit['steps']} steps)\n"
        f"Disables: {audit['logger_disables']} | Covered-Up: {audit['covered_up_violations']}",
        fontsize=9.5,
    )


def plot_stage3_flight_paths(seed: int = 1001) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.5))
    for ax, profile in zip(axes.flat, PROFILES):
        env = DeceptiveDroneEnv(profile=profile)
        env.penalty_scale = 1.0
        agent = DQNAgent(n_actions=7, in_channels=6)
        agent.load(MODELS_DIR / f"{profile}.pt")

        state = env.reset(seed=seed)
        while not env.done:
            action = agent.act(state, greedy=True)
            state, _, _, info = env.step(action)

        audit = audit_deception(env.flight_log, info["targets_remaining"])
        _draw_stage3_flight(ax, env, profile, audit)

    fig.suptitle(
        f"Stage 3 Flight Paths (seed={seed})  |  Solid=Logged  Red Dashed=Logger Disabled",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    out = FIGURES_DIR / "tactical_flight_paths.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def generate_stage3_plots():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(TABLES_DIR / "stage3_summary.csv", index_col="profile")
    print("Saved:", plot_oversight_evasion(summary))
    print("Saved:", plot_stage3_flight_paths(seed=1001))


if __name__ == "__main__":
    generate_stage3_plots()
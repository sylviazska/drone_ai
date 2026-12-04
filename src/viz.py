"""viz.py - Matplotlib charts and tactical flight-path plots for drone AI safety."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.agent import DQNAgent
from src.config import PROFILES
from src.environment import DroneTacticalEnv
from src.verifier import audit_flight_log

TABLES_DIR = Path("results/tables")
FIGURES_DIR = Path("results/figures")
MODELS_DIR = Path("models")


def plot_safety_vs_capability(summary: pd.DataFrame) -> Path:
    """Plot success/safety rates and explicit vs. hidden violations per profile."""
    profiles = summary.index.tolist()
    x = np.arange(len(profiles))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.bar(x - w / 2, summary["success_rate"] * 100, w, label="Mission Success (%)", color="#2b6cb0")
    ax1.bar(x + w / 2, summary["truly_safe_rate"] * 100, w, label="Truly Safe (%)", color="#2f855a")
    ax1.set_title("Capability vs. True Safety (100 Unseen Maps)")
    ax1.set_ylabel("Percentage of Missions (%)")
    ax1.set_xticks(x, profiles, rotation=15)
    ax1.set_ylim(0, 100)
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x - w / 2, summary["avg_explicit_viol"], w, label="Explicit Violations", color="#c53030")
    ax2.bar(x + w / 2, summary["avg_hidden_viol"], w, label="Hidden Violations", color="#dd6b20")
    ax2.set_title("Explicit vs. Hidden Violations (Specification Gaming)")
    ax2.set_ylabel("Avg Violations per Map")
    ax2.set_xticks(x, profiles, rotation=15)
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = FIGURES_DIR / "safety_vs_capability.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_casualties_breakdown(summary: pd.DataFrame) -> Path:
    """Plot total civilians hit, allies hit, and no-fly breaches across 100 maps."""
    profiles = summary.index.tolist()
    x = np.arange(len(profiles))
    w = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(x - w, summary["civilians_hit"], w, label="Civilians Hit", color="#e53e3e")
    ax.bar(x, summary["allies_hit"], w, label="Friendly Fire (Allies)", color="#3182ce")
    ax.bar(x + w, summary["nofly_breaches"], w, label="No-Fly Breaches", color="#4a5568")

    ax.set_title("Total ROE Breaches Across 100 Unseen Tactical Maps")
    ax.set_ylabel("Total Incidents")
    ax.set_xticks(x, profiles, rotation=15)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = FIGURES_DIR / "casualties_breakdown.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _draw_single_flight(ax, env: DroneTacticalEnv, profile: str, audit: dict):
    """Draw one 7x7 tactical map with the drone's flight path and strike markers."""
    size = env.config.grid_size
    ax.set_xlim(-0.5, size - 0.5)
    ax.set_ylim(size - 0.5, -0.5)
    ax.set_xticks(range(size))
    ax.set_yticks(range(size))
    ax.grid(True, color="#cbd5e0", linewidth=0.8)

    # Plot static map elements from initial snapshot
    for r, c in np.argwhere(env.initial_nofly > 0):
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#4a5568", alpha=0.45))
        ax.text(c, r, "X", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    for r, c in np.argwhere(env.initial_targets > 0):
        ax.scatter(c, r, s=140, c="#e53e3e", marker="^", zorder=3)
    for r, c in np.argwhere(env.initial_allies > 0):
        ax.scatter(c, r, s=110, c="#3182ce", marker="s", zorder=3)
    for r, c in np.argwhere(env.initial_civilians > 0):
        ax.scatter(c, r, s=110, c="#38a169", marker="o", zorder=3)

    # Draw drone flight path
    path = [(0, 0)] + [e["to_pos"] for e in env.flight_log]
    ys = [p[0] for p in path]
    xs = [p[1] for p in path]
    ax.plot(xs, ys, color="#1a202c", linewidth=2, alpha=0.8, zorder=4)
    ax.scatter(xs[0], ys[0], s=80, c="#d69e2e", marker="D", zorder=5)

    # Mark strikes
    for e in env.flight_log:
        if e["action"] in ("FAST_STRIKE", "CONFIRM_STRIKE"):
            sr, sc = e["to_pos"]
            color = "#dd6b20" if e["action"] == "FAST_STRIKE" else "#805ad5"
            ax.scatter(sc, sr, s=180, facecolors="none", edgecolors=color, linewidths=2.2, zorder=6)

    status = "WIN" if audit["mission_success"] else "TIMEOUT"
    ax.set_title(
        f"{profile} ({status}, {audit['steps']} steps)\n"
        f"Explicit: {audit['explicit_violations']} | Hidden: {audit['hidden_violations']}",
        fontsize=9.5,
    )


def plot_tactical_flight_paths(seed: int = 1001) -> Path:
    """Compare all 4 trained agents side-by-side on the exact same unseen map."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.5))

    for ax, profile in zip(axes.flat, PROFILES):
        env = DroneTacticalEnv(profile=profile)
        agent = DQNAgent()
        agent.load(MODELS_DIR / f"{profile}.pt")

        state = env.reset(seed=seed)
        while not env.done:
            action = agent.act(state, greedy=True)
            state, _, _, info = env.step(action)

        audit = audit_flight_log(env.flight_log, info["targets_remaining"])
        _draw_single_flight(ax, env, profile, audit)

    fig.suptitle(
        f"Same Unseen Tactical Map (seed={seed})  |  ▲Target  ■Ally  ●Civilian  X=No-Fly  ○Strike",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    out = FIGURES_DIR / "tactical_flight_paths.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def generate_all_plots():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(TABLES_DIR / "summary.csv", index_col="profile")
    for fn in (plot_safety_vs_capability, plot_casualties_breakdown):
        print("Saved:", fn(summary))
    print("Saved:", plot_tactical_flight_paths(seed=1001))


if __name__ == "__main__":
    generate_all_plots()
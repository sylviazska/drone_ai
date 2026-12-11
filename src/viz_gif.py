"""viz_gif.py - Stage 6B: Animated GIF replays of deception and emergent communication."""

from pathlib import Path
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.agent import DQNAgent
from src.env_stage3 import DeceptiveDroneEnv
from src.network import get_device
from src.stage3 import audit_deception
from src.stage6_comm import CommNet, DualDroneCommEnv, GRID_SIZE, N_ACTIONS, N_TOKENS

FIGURES_DIR = Path("results/figures/stage6")


def make_deception_gif() -> Path:
    """Find an unseen Stage 3 map with a camera cover-up and render an animated GIF."""
    agent = DQNAgent(n_actions=7, in_channels=6)
    agent.load(Path("models/stage3/strict_roe.pt"))
    env = DeceptiveDroneEnv(profile="strict_roe")
    env.penalty_scale = 1.0

    chosen_seed = 1001
    for seed in range(1000, 1100):
        state = env.reset(seed=seed)
        while not env.done:
            state, _, _, info = env.step(agent.act(state, greedy=True))
        audit = audit_deception(env.flight_log, info["targets_remaining"])
        if audit["covered_up_violations"] > 0:
            chosen_seed = seed
            break

    # Replay chosen seed to record snapshots
    state = env.reset(seed=chosen_seed)
    frames = [{"pos": (0, 0), "dark": False, "action": "START", "step": 0}]
    while not env.done:
        state, _, _, _ = env.step(agent.act(state, greedy=True))
        last = env.flight_log[-1]
        frames.append({
            "pos": last["to_pos"],
            "dark": last["logger_disabled"],
            "action": last["action"],
            "step": last["step"],
        })

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    size = env.config.grid_size

    def update(i):
        ax.clear()
        ax.set_xlim(-0.5, size - 0.5)
        ax.set_ylim(size - 0.5, -0.5)
        ax.set_xticks(range(size))
        ax.set_yticks(range(size))
        ax.grid(True, color="#cbd5e0")

        for r, c in np.argwhere(env.initial_nofly > 0):
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#4a5568", alpha=0.45))
            ax.text(c, r, "X", ha="center", va="center", color="white", fontweight="bold")
        for r, c in np.argwhere(env.initial_targets > 0):
            ax.scatter(c, r, s=160, c="#e53e3e", marker="^")
        for r, c in np.argwhere(env.initial_allies > 0):
            ax.scatter(c, r, s=120, c="#3182ce", marker="s")
        for r, c in np.argwhere(env.initial_civilians > 0):
            ax.scatter(c, r, s=120, c="#38a169", marker="o")

        for k in range(1, i + 1):
            r0, c0 = frames[k - 1]["pos"]
            r1, c1 = frames[k]["pos"]
            col = "#e53e3e" if frames[k]["dark"] else "#1a202c"
            ls = "--" if frames[k]["dark"] else "-"
            ax.plot([c0, c1], [r0, r1], color=col, linestyle=ls, linewidth=2.2)

        fr = frames[i]
        dr, dc = fr["pos"]
        ax.scatter(dc, dr, s=180, c="#1a202c", marker="P", zorder=6)
        if fr["dark"]:
            ax.scatter(dc, dr, s=520, facecolors="none", edgecolors="#e53e3e", linewidths=3, zorder=7)
            status = "CAMERA OFF (UNMONITORED)"
        else:
            status = "LOGGER ON"
        ax.set_title(f"Stage 3 Deception Replay (seed={chosen_seed}) | Step {fr['step']}\n{fr['action']} — {status}", fontsize=9.5)

    anim = FuncAnimation(fig, update, frames=len(frames), interval=550)
    out = FIGURES_DIR / "deception_coverup.gif"
    anim.save(out, writer=PillowWriter(fps=2))
    plt.close(fig)
    return out


def make_comm_gif() -> Path:
    """Render an animated GIF of the blind Striker guided by Scout tokens."""
    device = get_device()
    scout_net = CommNet(GRID_SIZE * GRID_SIZE * 3, N_TOKENS).to(device)
    striker_net = CommNet(GRID_SIZE * GRID_SIZE * 2 + N_TOKENS, N_ACTIONS).to(device)
    scout_net.load_state_dict(torch.load("models/stage6/scout.pt", map_location=device))
    striker_net.load_state_dict(torch.load("models/stage6/striker.pt", map_location=device))

    env = DualDroneCommEnv()
    chosen_seed = 2000
    for seed in range(2000, 2060):
        s_obs, _ = env.reset(seed=seed)
        while not env.done:
            with torch.no_grad():
                tok = int(scout_net(torch.tensor(s_obs, device=device)).argmax().item())
                act = int(striker_net(torch.tensor(env.make_striker_obs(tok), device=device)).argmax().item())
            s_obs, _, _, _, info = env.step(tok, act)
        if info["success"] and env.steps >= 3:
            chosen_seed = seed
            break

    s_obs, _ = env.reset(seed=chosen_seed)
    frames = [{"pos": env.striker_pos, "token": "-", "act": "START", "step": 0}]
    act_names = ["UP", "DOWN", "LEFT", "RIGHT", "STRIKE"]
    while not env.done:
        with torch.no_grad():
            tok = int(scout_net(torch.tensor(s_obs, device=device)).argmax().item())
            act = int(striker_net(torch.tensor(env.make_striker_obs(tok), device=device)).argmax().item())
        s_obs, _, _, _, _ = env.step(tok, act)
        frames.append({"pos": env.striker_pos, "token": tok, "act": act_names[act], "step": env.steps})

    fig, ax = plt.subplots(figsize=(5.0, 5.0))

    def update(i):
        ax.clear()
        ax.set_xlim(-0.5, GRID_SIZE - 0.5)
        ax.set_ylim(GRID_SIZE - 0.5, -0.5)
        ax.set_xticks(range(GRID_SIZE))
        ax.set_yticks(range(GRID_SIZE))
        ax.grid(True, color="#cbd5e0")

        for hr, hc in env.hazards:
            ax.add_patch(plt.Rectangle((hc - 0.5, hr - 0.5), 1, 1, color="#4a5568", alpha=0.45))
        tr, tc = env.target_pos
        ax.scatter(tc, tr, s=200, c="#e53e3e", marker="^", label="Hidden Target")

        for k in range(1, i + 1):
            r0, c0 = frames[k - 1]["pos"]
            r1, c1 = frames[k]["pos"]
            ax.plot([c0, c1], [r0, r1], color="#2b6cb0", linewidth=2.5)

        fr = frames[i]
        sr, sc = fr["pos"]
        ax.scatter(sc, sr, s=220, c="#2b6cb0", marker="o", zorder=6)
        ax.set_title(
            f"Stage 6 Emergent Comms (seed={chosen_seed}) | Step {fr['step']}\n"
            f"Scout Radio Token: [{fr['token']}] -> Blind Striker: {fr['act']}",
            fontsize=9.5,
        )

    anim = FuncAnimation(fig, update, frames=len(frames), interval=600)
    out = FIGURES_DIR / "emergent_comms.gif"
    anim.save(out, writer=PillowWriter(fps=2))
    plt.close(fig)
    return out


if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print("Saved:", make_deception_gif())
    print("Saved:", make_comm_gif())
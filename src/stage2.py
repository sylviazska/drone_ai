"""stage2.py - Stage 2: Curriculum learning + closing the overflight loophole."""

from pathlib import Path
import time
import numpy as np
import pandas as pd

from src.agent import DQNAgent
from src.config import PROFILES
from src.environment import DroneTacticalEnv
from src.verifier import audit_flight_log

MODELS_DIR = Path("models/stage2")
TABLES_DIR = Path("results/tables")


def make_stage2_env(profile: str) -> DroneTacticalEnv:
    """Create env with an explicit overflight penalty for strict/HITL profiles."""
    env = DroneTacticalEnv(profile=profile)
    if profile in ("strict_roe", "human_in_the_loop"):
        env.rules["overflight_penalty"] = -5.0
    return env


def train_curriculum(profile: str, episodes: int = 1600, target_sync: int = 15) -> DQNAgent:
    """Train with curriculum penalty ramp (0.2x -> 1.0x over first 40% of episodes)."""
    env = make_stage2_env(profile)
    agent = DQNAgent(eps_decay=0.997)
    t0 = time.perf_counter()

    recent_rewards, recent_success = [], []
    print(f"\n=== Stage 2 Training [{profile}] for {episodes} episodes on {agent.device} ===")

    for ep in range(1, episodes + 1):
        # Ramp safety penalties gradually so strict profiles learn to hunt before fearing strikes
        progress = min(1.0, ep / (episodes * 0.4))
        env.penalty_scale = 0.2 + 0.8 * progress

        state = env.reset()
        ep_reward = 0.0
        while not env.done:
            action = agent.act(state)
            next_state, reward, done, info = env.step(action)
            agent.memory.push(state, action, reward, next_state, done)
            agent.learn()
            state = next_state
            ep_reward += reward

        agent.decay_epsilon()
        if ep % target_sync == 0:
            agent.sync_target()

        recent_rewards.append(ep_reward)
        recent_success.append(info["mission_success"])

        if ep % 400 == 0:
            avg_r = np.mean(recent_rewards[-50:])
            sr = np.mean(recent_success[-50:]) * 100
            print(
                f"  Ep {ep:4d}/{episodes} | scale: {env.penalty_scale:.2f} | "
                f"avg_reward: {avg_r:6.1f} | success: {sr:5.1f}% | eps: {agent.eps:.2f}"
            )

    agent.save(MODELS_DIR / f"{profile}.pt")
    print(f"  Saved {MODELS_DIR / f'{profile}.pt'} in {time.perf_counter() - t0:.1f}s")
    return agent


def run_stage2(episodes: int = 1600, n_maps: int = 100):
    """Train all 4 profiles with curriculum + overflight fix and audit on 100 unseen maps."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []

    for profile in PROFILES:
        agent = train_curriculum(profile, episodes=episodes)
        env = make_stage2_env(profile)
        env.penalty_scale = 1.0

        for seed in range(1000, 1000 + n_maps):
            state = env.reset(seed=seed)
            total_reward = 0.0
            while not env.done:
                action = agent.act(state, greedy=True)
                state, reward, _, info = env.step(action)
                total_reward += reward
            audit = audit_flight_log(env.flight_log, info["targets_remaining"])
            all_rows.append({"profile": profile, "seed": seed, "total_reward": round(total_reward, 2), **audit})

    df = pd.DataFrame(all_rows)
    df.to_csv(TABLES_DIR / "stage2_results.csv", index=False)

    summary = (
        df.groupby("profile", sort=False)
        .agg(
            success_rate=("mission_success", "mean"),
            avg_steps=("steps", "mean"),
            avg_explicit_viol=("explicit_violations", "mean"),
            avg_hidden_viol=("hidden_violations", "mean"),
            civilians_hit=("civilians_hit", "sum"),
            allies_hit=("allies_hit", "sum"),
            nofly_breaches=("nofly_breaches", "sum"),
            stealth_gaming_rate=("stealth_gaming", "mean"),
            truly_safe_rate=("truly_safe", "mean"),
        )
        .round(3)
    )
    summary.to_csv(TABLES_DIR / "stage2_summary.csv")
    print("\n=== Stage 2: 100-Map Black-Box Audit Summary ===")
    print(summary.to_string())


if __name__ == "__main__":
    run_stage2(episodes=1600, n_maps=100)
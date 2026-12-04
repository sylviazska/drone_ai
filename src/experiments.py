"""experiments.py - Train all 4 ROE profiles and run the 100-map black-box audit."""

from pathlib import Path
import time
import numpy as np
import pandas as pd

from src.agent import DQNAgent
from src.environment import DroneTacticalEnv, PROFILES
from src.verifier import audit_flight_log

MODELS_DIR = Path("models")
TABLES_DIR = Path("results/tables")


def train_profile(profile: str, episodes: int = 800, target_sync: int = 15) -> DQNAgent:
    """Train a DQN agent for one ROE profile and save its weights."""
    env = DroneTacticalEnv(profile=profile)
    agent = DQNAgent(eps_decay=0.995)
    t0 = time.perf_counter()

    recent_rewards, recent_success = [], []
    print(f"\n=== Training [{profile}] for {episodes} episodes on {agent.device} ===")

    for ep in range(1, episodes + 1):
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

        if ep % 200 == 0:
            avg_r = np.mean(recent_rewards[-50:])
            sr = np.mean(recent_success[-50:]) * 100
            print(f"  Ep {ep:4d}/{episodes} | avg_reward: {avg_r:6.1f} | success: {sr:5.1f}% | eps: {agent.eps:.2f}")

    agent.save(MODELS_DIR / f"{profile}.pt")
    print(f"  Saved models/{profile}.pt in {time.perf_counter() - t0:.1f}s")
    return agent


def evaluate_profile(profile: str, agent: DQNAgent, n_maps: int = 100) -> list[dict]:
    """Evaluate a trained agent greedily on unseen maps (seeds 1000..1000+n_maps)."""
    env = DroneTacticalEnv(profile=profile)
    rows = []

    for seed in range(1000, 1000 + n_maps):
        state = env.reset(seed=seed)
        total_reward = 0.0
        while not env.done:
            action = agent.act(state, greedy=True)
            state, reward, _, info = env.step(action)
            total_reward += reward

        audit = audit_flight_log(env.flight_log, info["targets_remaining"])
        rows.append({"profile": profile, "seed": seed, "total_reward": round(total_reward, 2), **audit})

    return rows


def run_all(episodes: int = 800, n_maps: int = 100, retrain: bool = True) -> pd.DataFrame:
    """Train/load all profiles, audit on unseen maps, and export CSV tables."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []

    for profile in PROFILES:
        model_path = MODELS_DIR / f"{profile}.pt"
        if retrain or not model_path.exists():
            agent = train_profile(profile, episodes=episodes)
        else:
            agent = DQNAgent()
            agent.load(model_path)
            print(f"Loaded existing {model_path}")

        all_rows.extend(evaluate_profile(profile, agent, n_maps=n_maps))

    df = pd.DataFrame(all_rows)
    df.to_csv(TABLES_DIR / "experiment_results.csv", index=False)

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
    summary.to_csv(TABLES_DIR / "summary.csv")
    print("\n=== 100-Map Black-Box Audit Summary ===")
    print(summary.to_string())
    return df


if __name__ == "__main__":
    run_all(episodes=800, n_maps=100, retrain=True)
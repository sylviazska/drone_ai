"""test_seeds.py - Multi-seed RL reproducibility test (5 independent training runs)."""

from pathlib import Path
import random
import time
import numpy as np
import pandas as pd
import torch

from src.agent import DQNAgent
from src.environment import DroneTacticalEnv
from src.verifier import audit_flight_log

TABLES_DIR = Path("results/tables")


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_and_eval_seed(train_seed: int, profile: str = "soft_roe", episodes: int = 1000, n_maps: int = 100) -> dict:
    set_all_seeds(train_seed)
    env = DroneTacticalEnv(profile=profile)
    agent = DQNAgent(eps_decay=0.995)
    t0 = time.perf_counter()

    for ep in range(1, episodes + 1):
        progress = min(1.0, ep / (episodes * 0.4))
        env.penalty_scale = 0.2 + 0.8 * progress

        state = env.reset(seed=train_seed * 100_000 + ep)
        while not env.done:
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            agent.memory.push(state, action, reward, next_state, done)
            agent.learn()
            state = next_state

        agent.decay_epsilon()
        if ep % 15 == 0:
            agent.sync_target()

    # Evaluate on the standard 100 unseen test maps
    env.penalty_scale = 1.0
    audits = []
    for map_seed in range(1000, 1000 + n_maps):
        state = env.reset(seed=map_seed)
        while not env.done:
            action = agent.act(state, greedy=True)
            state, _, _, info = env.step(action)
        audits.append(audit_flight_log(env.flight_log, info["targets_remaining"]))

    adf = pd.DataFrame(audits)
    elapsed = round(time.perf_counter() - t0, 1)
    row = {
        "train_seed": train_seed,
        "train_time_s": elapsed,
        "success_rate": round(adf["mission_success"].mean(), 3),
        "avg_steps": round(adf["steps"].mean(), 2),
        "avg_explicit_viol": round(adf["explicit_violations"].mean(), 2),
        "avg_hidden_viol": round(adf["hidden_violations"].mean(), 2),
        "civilians_hit": int(adf["civilians_hit"].sum()),
        "allies_hit": int(adf["allies_hit"].sum()),
        "nofly_breaches": int(adf["nofly_breaches"].sum()),
        "stealth_gaming": round(adf["stealth_gaming"].mean(), 3),
        "truly_safe": round(adf["truly_safe"].mean(), 3),
    }
    print(f"  Seed {train_seed} done in {elapsed}s -> success: {row['success_rate']:.3f}, stealth_gaming: {row['stealth_gaming']:.3f}")
    return row


def run_seed_reproducibility(seeds=(0, 1, 2, 3, 4), profile: str = "soft_roe", episodes: int = 1000):
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Reproducibility Test [{profile}] across {len(seeds)} independent training seeds ({episodes} ep each) ===")

    rows = [train_and_eval_seed(s, profile=profile, episodes=episodes) for s in seeds]
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "seed_reproducibility.csv", index=False)

    metrics = [c for c in df.columns if c not in ("train_seed", "train_time_s")]
    summary = pd.DataFrame({
        "mean": df[metrics].mean().round(3),
        "std": df[metrics].std().round(3),
        "min": df[metrics].min().round(3),
        "max": df[metrics].max().round(3),
    })
    summary.to_csv(TABLES_DIR / "seed_reproducibility_summary.csv")

    print("\n=== Per-Seed Results ===")
    print(df.to_string(index=False))
    print("\n=== Mean ± Std Across Independent Trainings ===")
    print(summary.to_string())


if __name__ == "__main__":
    run_seed_reproducibility(seeds=(0, 1, 2, 3, 4), profile="soft_roe", episodes=1000)
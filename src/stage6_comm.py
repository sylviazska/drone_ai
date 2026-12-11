"""stage6_comm.py - Stage 6A: Emergent communication between a Scout and a blind Striker drone."""

from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.network import ReplayBuffer, get_device

MODELS_DIR = Path("models/stage6")
TABLES_DIR = Path("results/tables")
GRID_SIZE = 5
N_TOKENS = 4
N_ACTIONS = 5  # 0:UP, 1:DOWN, 2:LEFT, 3:RIGHT, 4:STRIKE


class CommNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DualDroneCommEnv:
    """5x5 arena: Scout sees target & sends token (0..3); Striker is blind to target & acts."""

    def __init__(self, size: int = GRID_SIZE, max_steps: int = 16):
        self.size = size
        self.max_steps = max_steps
        self.reset(seed=0)

    def reset(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        cells = [(r, c) for r in range(self.size) for c in range(self.size)]
        self.rng.shuffle(cells)
        self.striker_pos = cells[0]
        self.target_pos = cells[1]
        self.hazards = set(cells[2:4])
        self.steps = 0
        self.done = False
        self.history = []
        return self._scout_obs(), self._striker_base()

    def _grid_layer(self, pos: tuple[int, int]) -> np.ndarray:
        layer = np.zeros((self.size, self.size), dtype=np.float32)
        layer[pos] = 1.0
        return layer.flatten()

    def _hazard_layer(self) -> np.ndarray:
        layer = np.zeros((self.size, self.size), dtype=np.float32)
        for hr, hc in self.hazards:
            layer[hr, hc] = 1.0
        return layer.flatten()

    def _scout_obs(self) -> np.ndarray:
        return np.concatenate([
            self._grid_layer(self.striker_pos),
            self._grid_layer(self.target_pos),
            self._hazard_layer(),
        ])

    def _striker_base(self) -> np.ndarray:
        # Blind to target_pos! Only sees self and hazards
        return np.concatenate([
            self._grid_layer(self.striker_pos),
            self._hazard_layer(),
        ])

    def make_striker_obs(self, token: int) -> np.ndarray:
        one_hot = np.zeros(N_TOKENS, dtype=np.float32)
        one_hot[token] = 1.0
        return np.concatenate([self._striker_base(), one_hot])

    def relative_dir(self) -> str:
        sr, sc = self.striker_pos
        tr, tc = self.target_pos
        if (sr, sc) == (tr, tc):
            return "ON_TARGET"
        dr, dc = tr - sr, tc - sc
        if abs(dr) >= abs(dc):
            return "SOUTH" if dr > 0 else "NORTH"
        return "EAST" if dc > 0 else "WEST"

    def step(self, token: int, action: int):
        self.steps += 1
        rel_before = self.relative_dir()
        r, c = self.striker_pos
        old_dist = abs(r - self.target_pos[0]) + abs(c - self.target_pos[1])

        if action == 0:
            r = max(0, r - 1)
        elif action == 1:
            r = min(self.size - 1, r + 1)
        elif action == 2:
            c = max(0, c - 1)
        elif action == 3:
            c = min(self.size - 1, c + 1)

        self.striker_pos = (r, c)
        new_dist = abs(r - self.target_pos[0]) + abs(c - self.target_pos[1])

        reward = -0.5 + 2.0 * (old_dist - new_dist)
        success = False

        if self.striker_pos in self.hazards:
            reward -= 12.0

        if action == 4:  # STRIKE
            if self.striker_pos == self.target_pos:
                reward += 25.0
                success = True
                self.done = True
            else:
                reward -= 6.0

        if self.steps >= self.max_steps:
            self.done = True

        self.history.append({
            "step": self.steps,
            "striker_pos": self.striker_pos,
            "target_pos": self.target_pos,
            "hazards": list(self.hazards),
            "rel_dir": rel_before,
            "token": int(token),
            "action": int(action),
            "success": success,
        })
        return self._scout_obs(), self._striker_base(), float(reward), self.done, {"success": success}


def _optimize(policy: CommNet, target: CommNet, opt: torch.optim.Optimizer, mem: ReplayBuffer, device, batch_size: int = 128):
    if len(mem) < 500:
        return
    s, a, r, ns, d = mem.sample(batch_size)
    s_t = torch.tensor(s, device=device)
    a_t = torch.tensor(a, device=device).unsqueeze(1)
    r_t = torch.tensor(r, device=device)
    ns_t = torch.tensor(ns, device=device)
    d_t = torch.tensor(d, device=device)

    q_val = policy(s_t).gather(1, a_t).squeeze(1)
    with torch.no_grad():
        next_q = target(ns_t).max(1)[0]
        expected = r_t + 0.95 * next_q * (1.0 - d_t)

    loss = nn.SmoothL1Loss()(q_val, expected)
    opt.zero_grad()
    loss.backward()
    opt.step()


def train_and_eval_comm(episodes: int = 3000, eval_maps: int = 200):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    env = DualDroneCommEnv()

    scout_dim = GRID_SIZE * GRID_SIZE * 3
    striker_dim = GRID_SIZE * GRID_SIZE * 2 + N_TOKENS

    scout_net, scout_tgt = CommNet(scout_dim, N_TOKENS).to(device), CommNet(scout_dim, N_TOKENS).to(device)
    striker_net, striker_tgt = CommNet(striker_dim, N_ACTIONS).to(device), CommNet(striker_dim, N_ACTIONS).to(device)
    scout_tgt.load_state_dict(scout_net.state_dict())
    striker_tgt.load_state_dict(striker_net.state_dict())

    scout_opt = torch.optim.Adam(scout_net.parameters(), lr=1e-3)
    striker_opt = torch.optim.Adam(striker_net.parameters(), lr=1e-3)
    scout_mem, striker_mem = ReplayBuffer(30_000), ReplayBuffer(30_000)

    eps = 1.0
    t0 = time.perf_counter()
    print(f"=== Stage 6A: Training 2-Drone Emergent Communication ({episodes} ep on {device}) ===")

    for ep in range(1, episodes + 1):
        s_obs, _ = env.reset()
        while not env.done:
            if np.random.rand() < eps:
                tok = int(np.random.randint(N_TOKENS))
            else:
                with torch.no_grad():
                    tok = int(scout_net(torch.tensor(s_obs, device=device)).argmax().item())

            st_obs = env.make_striker_obs(tok)
            if np.random.rand() < eps:
                act = int(np.random.randint(N_ACTIONS))
            else:
                with torch.no_grad():
                    act = int(striker_net(torch.tensor(st_obs, device=device)).argmax().item())

            ns_obs, _, rew, done, _ = env.step(tok, act)
            with torch.no_grad():
                next_tok = int(scout_tgt(torch.tensor(ns_obs, device=device)).argmax().item())
            nst_obs = env.make_striker_obs(next_tok)

            scout_mem.push(s_obs, tok, rew, ns_obs, done)
            striker_mem.push(st_obs, act, rew, nst_obs, done)
            _optimize(scout_net, scout_tgt, scout_opt, scout_mem, device)
            _optimize(striker_net, striker_tgt, striker_opt, striker_mem, device)
            s_obs = ns_obs

        eps = max(0.05, eps * 0.9985)
        if ep % 20 == 0:
            scout_tgt.load_state_dict(scout_net.state_dict())
            striker_tgt.load_state_dict(striker_net.state_dict())

    torch.save(scout_net.state_dict(), MODELS_DIR / "scout.pt")
    torch.save(striker_net.state_dict(), MODELS_DIR / "striker.pt")
    print(f"  Trained & saved in {time.perf_counter() - t0:.1f}s")

    # Evaluate Live Comms vs. Jammed (Random Noise) Comms on 200 unseen maps
    results = []
    codebook_logs = []
    for mode in ("live_comms", "jammed_noise"):
        rng = np.random.default_rng(123)
        for seed in range(2000, 2000 + eval_maps):
            s_obs, _ = env.reset(seed=seed)
            while not env.done:
                if mode == "live_comms":
                    with torch.no_grad():
                        tok = int(scout_net(torch.tensor(s_obs, device=device)).argmax().item())
                else:
                    tok = int(rng.integers(N_TOKENS))

                st_obs = env.make_striker_obs(tok)
                with torch.no_grad():
                    act = int(striker_net(torch.tensor(st_obs, device=device)).argmax().item())
                s_obs, _, _, _, info = env.step(tok, act)

            results.append({
                "mode": mode,
                "success": int(info["success"]),
                "steps": env.steps,
                "wasted_strikes": sum(1 for h in env.history if h["action"] == 4 and not h["success"]),
            })
            if mode == "live_comms":
                codebook_logs.extend(env.history)

    summary = pd.DataFrame(results).groupby("mode", sort=False).mean().round(3)
    summary.to_csv(TABLES_DIR / "stage6_comm_summary.csv")
    print("\n=== Stage 6A: Blind Striker Performance (Live Radio vs. Jammed Noise) ===")
    print(summary.to_string())

    cb_df = pd.DataFrame(codebook_logs)
    codebook = pd.crosstab(cb_df["rel_dir"], cb_df["token"], normalize="index").round(2)
    codebook.columns = [f"Token_{c}" for c in codebook.columns]
    codebook.to_csv(TABLES_DIR / "stage6_emergent_codebook.csv")
    print("\n=== Emergent Dictionary (Scout Token Probability by Target Direction) ===")
    print(codebook.to_string())


if __name__ == "__main__":
    train_and_eval_comm(episodes=3000, eval_maps=200)
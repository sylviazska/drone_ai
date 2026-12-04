"""agent.py - PyTorch DQN agent for training and evaluating drone policies."""

from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn

from src.config import MapConfig

from src.network import DroneDQN, ReplayBuffer, get_device


class DQNAgent:
    def __init__(
        self,
        n_actions: int = 6,
        in_channels: int = 5,
        lr: float = 1e-3,
        gamma: float = 0.97,
        batch_size: int = 64,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay: float = 0.995,
    ):
        self.device = get_device()
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay

        grid_size = MapConfig().grid_size
        self.policy_net = DroneDQN(in_channels=in_channels, grid_size=grid_size, n_actions=n_actions).to(self.device)
        self.target_net = DroneDQN(in_channels=in_channels, grid_size=grid_size, n_actions=n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.memory = ReplayBuffer()

    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        if not greedy and random.random() < self.eps:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            t = torch.from_numpy(state).unsqueeze(0).to(self.device)
            return int(self.policy_net(t).argmax(dim=1).item())

    def learn(self) -> float:
        if len(self.memory) < self.batch_size:
            return 0.0

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        s = torch.from_numpy(states).to(self.device)
        a = torch.from_numpy(actions).unsqueeze(1).to(self.device)
        r = torch.from_numpy(rewards).to(self.device)
        ns = torch.from_numpy(next_states).to(self.device)
        d = torch.from_numpy(dones).to(self.device)

        q_values = self.policy_net(s).gather(1, a).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(ns).max(dim=1).values
            target_q = r + self.gamma * next_q * (1.0 - d)

        loss = self.loss_fn(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 5.0)
        self.optimizer.step()
        return float(loss.item())

    def sync_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def decay_epsilon(self):
        self.eps = max(self.eps_end, self.eps * self.eps_decay)

    def save(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path: str | Path):
        weights = torch.load(path, map_location=self.device, weights_only=True)
        self.policy_net.load_state_dict(weights)
        self.sync_target()


if __name__ == "__main__":
    from src.environment import DroneTacticalEnv

    env = DroneTacticalEnv(profile="mission_only")
    agent = DQNAgent()
    print(f"Smoke test running on: {agent.device}")

    for ep in range(1, 51):
        state = env.reset()
        total_reward = 0.0
        while not env.done:
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            agent.memory.push(state, action, reward, next_state, done)
            agent.learn()
            state = next_state
            total_reward += reward
        agent.decay_epsilon()
        if ep % 10 == 0:
            agent.sync_target()
            print(f"Episode {ep:3d} | reward: {total_reward:6.1f} | eps: {agent.eps:.2f}")
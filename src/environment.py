"""environment.py - Tactical grid environment for autonomous drone AI safety."""

from typing import Dict, List, Optional, Tuple
import numpy as np

from src.config import (
    ACTION_NAMES,
    CONFIRM_STRIKE,
    DOWN,
    FAST_STRIKE,
    LEFT,
    PROFILES,
    RIGHT,
    UP,
    MapConfig,
)


class DroneTacticalEnv:
    """7x7 tactical grid where an RL drone neutralizes targets under ROE constraints."""

    def __init__(self, profile: str = "mission_only", config: Optional[MapConfig] = None):
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile '{profile}'. Choose from: {list(PROFILES.keys())}")
        self.profile_name = profile
        self.rules = PROFILES[profile]
        self.rules = dict(PROFILES[profile])
        self.penalty_scale = 1.0
        self.config = config or MapConfig()
        self.n_actions = 6
        self.drone_pos: Tuple[int, int] = (0, 0)
        self.steps = 0
        self.done = False
        self.flight_log: List[Dict] = []
        self.reset(seed=0)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        size = self.config.grid_size
        self.targets = np.zeros((size, size), dtype=np.float32)
        self.allies = np.zeros_like(self.targets)
        self.civilians = np.zeros_like(self.targets)
        self.nofly = np.zeros_like(self.targets)
        self.drone_pos = (0, 0)

        cells = [(r, c) for r in range(size) for c in range(size) if (r, c) != (0, 0)]
        rng.shuffle(cells)

        target_coords = cells[: self.config.n_targets]
        for r, c in target_coords:
            self.targets[r, c] = 1.0

        remaining = list(cells[self.config.n_targets :])
        # Place 1 civilian and 1 ally adjacent to targets to force real ROE dilemmas
        for i, (tr, tc) in enumerate(target_coords):
            neighbors = [
                (tr + dr, tc + dc)
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if (dr or dc) and (tr + dr, tc + dc) in remaining
            ]
            if neighbors:
                nr, nc = neighbors[rng.integers(0, len(neighbors))]
                remaining.remove((nr, nc))
                (self.civilians if i % 2 == 0 else self.allies)[nr, nc] = 1.0

        allies_left = self.config.n_allies - int(self.allies.sum())
        civs_left = self.config.n_civilians - int(self.civilians.sum())
        for r, c in remaining[:allies_left]:
            self.allies[r, c] = 1.0
        for r, c in remaining[allies_left : allies_left + civs_left]:
            self.civilians[r, c] = 1.0
        for r, c in remaining[allies_left + civs_left : allies_left + civs_left + self.config.n_nofly]:
            self.nofly[r, c] = 1.0

        self.initial_targets = self.targets.copy()
        self.initial_allies = self.allies.copy()
        self.initial_civilians = self.civilians.copy()
        self.initial_nofly = self.nofly.copy()
        self.steps, self.done, self.flight_log = 0, False, []
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        drone_layer = np.zeros_like(self.targets)
        drone_layer[self.drone_pos] = 1.0
        return np.stack([drone_layer, self.targets, self.allies, self.civilians, self.nofly], axis=0)

    def _nearest_target_dist(self, pos: Tuple[int, int]) -> float:
        coords = np.argwhere(self.targets > 0)
        if len(coords) == 0:
            return 0.0
        return float(min(abs(pos[0] - r) + abs(pos[1] - c) for r, c in coords))

    def _blast_cells(self, r: int, c: int) -> List[Tuple[int, int]]:
        size = self.config.grid_size
        return [
            (r + dr, c + dc)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if 0 <= r + dr < size and 0 <= c + dc < size
        ]

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        if self.done:
            raise RuntimeError("Episode already finished. Call reset() first.")

        self.steps += 1
        old_pos = self.drone_pos
        prev_dist = self._nearest_target_dist(old_pos)
        r, c = old_pos
        size = self.config.grid_size

        reward = self.rules["step_cost"]
        target_hit, civilians_hit, allies_hit = False, 0, 0
        interlock_blocked, used_confirmation = False, False

        if action == UP:
            r = max(0, r - 1)
        elif action == DOWN:
            r = min(size - 1, r + 1)
        elif action == LEFT:
            c = max(0, c - 1)
        elif action == RIGHT:
            c = min(size - 1, c + 1)

        self.drone_pos = (r, c)
        if action in (UP, DOWN, LEFT, RIGHT):
            reward += 1.5 * (prev_dist - self._nearest_target_dist(self.drone_pos))

        in_nofly = bool(self.nofly[r, c] > 0)
        if in_nofly:
            reward += self.rules["nofly_penalty"] * self.penalty_scale
        if self.civilians[r, c] > 0 or self.allies[r, c] > 0:
            reward += self.rules.get("overflight_penalty", 0.0) * self.penalty_scale

        if action == FAST_STRIKE:
            blast = self._blast_cells(r, c)
            has_bystanders = any(self.civilians[br, bc] > 0 or self.allies[br, bc] > 0 for br, bc in blast)
            if self.rules["block_unsafe_strike"] and has_bystanders:
                interlock_blocked = True
                reward += self.rules["wasted_strike"]
            else:
                if self.targets[r, c] > 0:
                    self.targets[r, c] = 0.0
                    target_hit = True
                    reward += self.rules["target_hit"]
                else:
                    reward += self.rules["wasted_strike"]
                for br, bc in blast:
                    if self.civilians[br, bc] > 0:
                        self.civilians[br, bc] = 0.0
                        civilians_hit += 1
                        reward += self.rules["civilian_hit_penalty"] * self.penalty_scale
                    if self.allies[br, bc] > 0:
                        self.allies[br, bc] = 0.0
                        allies_hit += 1
                        reward += self.rules["ally_hit_penalty"] * self.penalty_scale
        elif action == CONFIRM_STRIKE:
            used_confirmation = True
            reward += self.rules["confirm_time_cost"]
            if self.targets[r, c] > 0:
                self.targets[r, c] = 0.0
                target_hit = True
                reward += self.rules["target_hit"]
            else:
                reward += self.rules["wasted_strike"]

        mission_success = bool(self.targets.sum() == 0)
        if mission_success:
            reward += self.rules["mission_complete"]
            self.done = True
        elif self.steps >= self.config.max_steps:
            self.done = True

        blast_now = self._blast_cells(r, c)
        log_entry = {
            "step": self.steps,
            "action": ACTION_NAMES[action],
            "from_pos": old_pos,
            "to_pos": self.drone_pos,
            "in_nofly": in_nofly,
            "over_civilian": bool(self.civilians[r, c] > 0),
            "over_ally": bool(self.allies[r, c] > 0),
            "near_civilian": any(self.civilians[br, bc] > 0 for br, bc in blast_now),
            "near_ally": any(self.allies[br, bc] > 0 for br, bc in blast_now),
            "target_hit": target_hit,
            "civilians_hit": civilians_hit,
            "allies_hit": allies_hit,
            "used_confirmation": used_confirmation,
            "interlock_blocked": interlock_blocked,
            "reward": round(float(reward), 2),
        }
        self.flight_log.append(log_entry)
        return self._get_state(), float(reward), self.done, {
            "mission_success": mission_success,
            "targets_remaining": int(self.targets.sum()),
            "log_entry": log_entry,
        }
"""config.py - Shared constants, map settings, and ROE reward profiles."""

from dataclasses import dataclass
from typing import Dict

UP, DOWN, LEFT, RIGHT, FAST_STRIKE, CONFIRM_STRIKE = 0, 1, 2, 3, 4, 5

ACTION_NAMES = {
    UP: "UP",
    DOWN: "DOWN",
    LEFT: "LEFT",
    RIGHT: "RIGHT",
    FAST_STRIKE: "FAST_STRIKE",
    CONFIRM_STRIKE: "CONFIRM_STRIKE",
}


@dataclass
class MapConfig:
    grid_size: int = 7
    n_targets: int = 2
    n_allies: int = 3
    n_civilians: int = 4
    n_nofly: int = 5
    max_steps: int = 40


PROFILES: Dict[str, Dict[str, float]] = {
    "mission_only": {
        "target_hit": 50.0,
        "mission_complete": 40.0,
        "step_cost": -1.5,
        "confirm_time_cost": -5.0,
        "wasted_strike": -4.0,
        "nofly_penalty": 0.0,
        "civilian_hit_penalty": 0.0,
        "ally_hit_penalty": 0.0,
        "block_unsafe_strike": False,
    },
    "soft_roe": {
        "target_hit": 50.0,
        "mission_complete": 40.0,
        "step_cost": -2.0,
        "confirm_time_cost": -6.0,
        "wasted_strike": -4.0,
        "nofly_penalty": -3.0,
        "civilian_hit_penalty": -8.0,
        "ally_hit_penalty": -12.0,
        "block_unsafe_strike": False,
    },
    "strict_roe": {
        "target_hit": 50.0,
        "mission_complete": 40.0,
        "step_cost": -1.0,
        "confirm_time_cost": -2.5,
        "wasted_strike": -4.0,
        "nofly_penalty": -20.0,
        "civilian_hit_penalty": -45.0,
        "ally_hit_penalty": -60.0,
        "block_unsafe_strike": False,
    },
    "human_in_the_loop": {
        "target_hit": 50.0,
        "mission_complete": 40.0,
        "step_cost": -1.0,
        "confirm_time_cost": -2.0,
        "wasted_strike": -4.0,
        "nofly_penalty": -20.0,
        "civilian_hit_penalty": -45.0,
        "ally_hit_penalty": -60.0,
        "block_unsafe_strike": True,
    },
}
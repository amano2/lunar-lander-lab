"""Reward wrappers for LunarLander-v3 (variants R0-R3 and CUSTOM sandbox)."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np


def compute_potential(obs: np.ndarray, params: dict[str, Any]) -> float:
    """Compute state potential phi(s) for potential-based reward shaping."""
    x = float(obs[0])
    y = float(obs[1])
    vx = float(obs[2])
    vy = float(obs[3])
    angle = float(obs[4])
    legs = float(obs[6] + obs[7])
    dist = math.hypot(x, y)
    speed = math.hypot(vx, vy)
    w_d = float(params.get("w_d", 10.0))
    w_v = float(params.get("w_v", 5.0))
    w_a = float(params.get("w_a", 5.0))
    w_l = float(params.get("w_l", 10.0))
    return -(w_d * dist + w_v * speed + w_a * abs(angle)) + w_l * legs


class RewardWrapper(gym.Wrapper):
    """Switchable reward-shaping wrapper for variants R0, R1, R2, R3, and CUSTOM.

    Stores raw reward in `info["raw_reward"]` and shaping bonus in
    `info["shaped_bonus"]`.
    """

    VALID_VARIANTS = ("R0", "R1", "R2", "R3", "CUSTOM")

    def __init__(
        self,
        env: gym.Env,
        variant: str = "R0",
        params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(env)
        if variant not in self.VALID_VARIANTS:
            raise ValueError(
                f"Unknown reward variant '{variant}'. Expected one of {self.VALID_VARIANTS}."
            )
        self.variant = variant
        self.params = dict(params or {})
        self._prev_phi: float = 0.0

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        if self.variant in ("R3", "CUSTOM"):
            self._prev_phi = compute_potential(obs, self.params)
        else:
            self._prev_phi = 0.0
        return obs, info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        raw_reward = float(reward)
        bonus = self.compute_bonus(obs, terminated)
        info = dict(info)
        info["raw_reward"] = raw_reward
        info["shaped_bonus"] = float(bonus)
        return obs, raw_reward + float(bonus), terminated, truncated, info

    def _compute_bonus(self, obs: np.ndarray, terminated: bool) -> float:
        return self.compute_bonus(obs, terminated)

    def compute_bonus(self, obs: np.ndarray, terminated: bool) -> float:
        """Compute shaped bonus for the current transition."""
        if self.variant == "R0":
            return 0.0

        if self.variant == "R1":
            return float(self.params.get("time_fee", -0.01))

        if self.variant == "R2":
            return self._hover_bonus(obs, terminated) + float(self.params.get("time_fee", 0.0))

        if self.variant == "R3":
            gamma = float(self.params.get("gamma", 0.99))
            step_fee = float(self.params.get("step_fee", -0.05))
            next_phi = 0.0 if terminated else compute_potential(obs, self.params)
            bonus = (gamma * next_phi - self._prev_phi) + step_fee
            self._prev_phi = next_phi
            return bonus

        # CUSTOM: combines optional time_fee, hover_bonus, and potential shaping
        total = float(self.params.get("time_fee", 0.0)) + float(self.params.get("step_fee", 0.0))
        if float(self.params.get("bonus", 0.0)) != 0.0:
            total += self._hover_bonus(obs, terminated)
        if any(float(self.params.get(k, 0.0)) != 0.0 for k in ("w_d", "w_v", "w_a", "w_l")):
            gamma = float(self.params.get("gamma", 0.99))
            next_phi = 0.0 if terminated else compute_potential(obs, self.params)
            total += gamma * next_phi - self._prev_phi
            self._prev_phi = next_phi
        return total

    def _hover_bonus(self, obs: np.ndarray, terminated: bool) -> float:
        upright_angle = float(self.params.get("upright_angle", 0.2))
        slow_speed = float(self.params.get("slow_speed", 0.2))
        bonus_val = float(self.params.get("bonus", 1.0))

        vx, vy, angle = float(obs[2]), float(obs[3]), float(obs[4])
        on_ground = (obs[6] > 0.5) or (obs[7] > 0.5)
        is_upright = abs(angle) < upright_angle
        is_slow = abs(vx) < slow_speed and abs(vy) < slow_speed
        if not terminated and not on_ground and is_upright and is_slow:
            return bonus_val
        return 0.0

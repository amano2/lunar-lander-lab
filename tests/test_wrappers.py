"""Unit tests for RewardWrapper (R0-R3)."""

from __future__ import annotations

import numpy as np
import pytest

from src.env import load_config, make_env
from src.wrappers import RewardWrapper, compute_potential


def test_r0_returns_exact_raw_reward() -> None:
    cfg = load_config("config.yaml")
    env = make_env(variant="R0", seed=0, config=cfg)
    try:
        env.reset(seed=0)
        _, reward, _, _, info = env.step(0)
        assert info["shaped_bonus"] == pytest.approx(0.0)
        assert reward == pytest.approx(info["raw_reward"])
    finally:
        env.close()


def test_r1_applies_time_fee() -> None:
    cfg = load_config("config.yaml")
    env = make_env(variant="R1", seed=0, config=cfg)
    try:
        env.reset(seed=0)
        _, reward, _, _, info = env.step(0)
        assert info["shaped_bonus"] == pytest.approx(-0.01)
        assert reward == pytest.approx(info["raw_reward"] - 0.01)
    finally:
        env.close()


def test_r2_bonus_only_when_upright_slow_and_airborne() -> None:
    env = make_env(variant=None, seed=0)
    wrapper = RewardWrapper(
        env,
        variant="R2",
        params={"upright_angle": 0.2, "slow_speed": 0.2, "bonus": 1.0, "time_fee": 0.0},
    )
    try:
        # Upright, slow, airborne -> +1.0
        obs_hover = np.array([0.0, 0.5, 0.05, -0.05, 0.05, 0.0, 0.0, 0.0], dtype=np.float32)
        assert wrapper._compute_bonus(obs_hover, terminated=False) == pytest.approx(1.0)

        # Tilted -> 0.0
        obs_tilted = np.array([0.0, 0.5, 0.05, -0.05, 0.5, 0.0, 0.0, 0.0], dtype=np.float32)
        assert wrapper._compute_bonus(obs_tilted, terminated=False) == pytest.approx(0.0)

        # Too fast -> 0.0
        obs_fast = np.array([0.0, 0.5, 0.5, -0.05, 0.05, 0.0, 0.0, 0.0], dtype=np.float32)
        assert wrapper._compute_bonus(obs_fast, terminated=False) == pytest.approx(0.0)

        # On ground (leg contact) -> 0.0
        obs_ground = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        assert wrapper._compute_bonus(obs_ground, terminated=False) == pytest.approx(0.0)

        # Terminated -> 0.0
        assert wrapper._compute_bonus(obs_hover, terminated=True) == pytest.approx(0.0)
    finally:
        wrapper.close()


def test_r3_potential_shaping_delta_and_step_fee() -> None:
    cfg = load_config("config.yaml")
    env = make_env(variant="R3", seed=0, config=cfg)
    try:
        obs0, _ = env.reset(seed=0)
        params = cfg["reward_variants"]["R3"]["params"]
        phi0 = compute_potential(obs0, params)
        obs1, reward, terminated, _, info = env.step(2)
        phi1 = 0.0 if terminated else compute_potential(obs1, params)
        expected_bonus = (params["gamma"] * phi1 - phi0) + params["step_fee"]
        assert info["shaped_bonus"] == pytest.approx(expected_bonus, abs=1e-5)
        assert reward == pytest.approx(info["raw_reward"] + expected_bonus, abs=1e-5)
    finally:
        env.close()

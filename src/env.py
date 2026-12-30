"""Environment factory, mission profiles, and config loader for LunarLander-v3."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import yaml
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.wrappers import RewardWrapper

ENV_ID = "LunarLander-v3"
WORLD_WIDTH = 20.0
WORLD_HEIGHT = 400.0 / 30.0


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML configuration from disk."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_variant_params(config: dict[str, Any], variant: str) -> dict[str, Any]:
    """Return reward parameters for a given variant from config."""
    if variant == "CUSTOM":
        return {}
    variants = config.get("reward_variants", {})
    if variant not in variants:
        raise ValueError(f"Variant '{variant}' not found in config.yaml.")
    return dict(variants[variant].get("params", {}) or {})


def get_mission_profile(config: dict[str, Any], mission_id: str | None = None) -> dict[str, Any]:
    """Return LunarLander-v3 physics/wind parameters for a mission profile."""
    defaults: dict[str, Any] = {
        "name": "Calm Moon",
        "gravity": -10.0,
        "enable_wind": False,
        "wind_power": 0.0,
        "turbulence_power": 0.0,
    }
    if not mission_id:
        return defaults
    profiles = config.get("mission_profiles", {})
    if mission_id not in profiles:
        raise ValueError(f"Mission profile '{mission_id}' not found in config.yaml.")
    merged = dict(defaults)
    merged.update(profiles[mission_id])
    return merged


def make_env(
    variant: str | None = None,
    seed: int = 0,
    config: dict[str, Any] | None = None,
    render_mode: str | None = None,
    monitor_path: str | None = None,
    mission: str | None = None,
    continuous: bool = False,
    custom_params: dict[str, Any] | None = None,
) -> gym.Env:
    """Create a LunarLander-v3 environment.

    Pass `variant=None` for raw evaluation (wrapper OFF).
    """
    cfg = config or load_config()
    env_id = cfg.get("env_id", ENV_ID)
    if env_id != ENV_ID:
        raise ValueError(f"Hard rule violation: env_id must be '{ENV_ID}', got '{env_id}'.")

    profile = get_mission_profile(cfg, mission)
    try:
        env = gym.make(
            env_id,
            render_mode=render_mode,
            continuous=continuous,
            gravity=float(profile["gravity"]),
            enable_wind=bool(profile["enable_wind"]),
            wind_power=float(profile["wind_power"]),
            turbulence_power=float(profile["turbulence_power"]),
        )
    except Exception as exc:
        msg = str(exc)
        if "box2d" in msg.lower() or "swig" in msg.lower():
            raise RuntimeError(
                'Box2D/swig missing: install swig, then run `pip install "gymnasium[box2d]"`.'
            ) from exc
        raise

    env.reset(seed=seed)
    env.action_space.seed(seed)

    if variant is not None:
        params = (
            dict(custom_params)
            if custom_params is not None
            else get_variant_params(cfg, variant)
        )
        env = RewardWrapper(env, variant=variant, params=params)

    if monitor_path is not None:
        Path(monitor_path).parent.mkdir(parents=True, exist_ok=True)
        env = Monitor(env, filename=monitor_path)

    return env


def extract_terrain_profile(env: gym.Env) -> dict[str, Any]:
    """Extract terrain polyline and helipad bounds from unwrapped LunarLander-v3."""
    u: Any = env.unwrapped
    pts: list[tuple[float, float]] = []
    moon = getattr(u, "moon", None)
    if moon is not None:
        for fix in moon.fixtures:
            shape = fix.shape
            if hasattr(shape, "vertex1") and hasattr(shape, "vertex2"):
                v1 = (round(float(shape.vertex1[0]), 4), round(float(shape.vertex1[1]), 4))
                v2 = (round(float(shape.vertex2[0]), 4), round(float(shape.vertex2[1]), 4))
                # Skip the bottom bounding segment (0,0)-(20,0)
                if v1 == (0.0, 0.0) and v2 == (WORLD_WIDTH, 0.0):
                    continue
                if not pts:
                    pts.append(v1)
                pts.append(v2)
    return {
        "world_width": WORLD_WIDTH,
        "world_height": WORLD_HEIGHT,
        "helipad_x1": float(getattr(u, "helipad_x1", 8.0)),
        "helipad_x2": float(getattr(u, "helipad_x2", 12.0)),
        "helipad_y": float(getattr(u, "helipad_y", WORLD_HEIGHT / 4.0)),
        "terrain": pts,
    }


def make_vec_env(
    variant: str | None,
    seed: int,
    n_envs: int,
    config: dict[str, Any],
    monitor_dir: str | Path | None = None,
    mission: str | None = None,
    custom_params: dict[str, Any] | None = None,
) -> DummyVecEnv:
    """Create a vectorized environment with distinct per-worker seeds."""

    def _make_thunk(rank: int) -> Callable[[], gym.Env]:
        def _init() -> gym.Env:
            mon = str(Path(monitor_dir) / f"monitor_{rank}") if monitor_dir is not None else None
            return make_env(
                variant=variant,
                seed=seed + rank,
                config=config,
                monitor_path=mon,
                mission=mission,
                custom_params=custom_params,
            )

        return _init

    return DummyVecEnv([_make_thunk(i) for i in range(n_envs)])

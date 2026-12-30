"""Environment check (F1) and random-agent 8-observation demo (F2)."""

from __future__ import annotations

import importlib
import sys

OBS_LABELS = [
    "x",
    "y",
    "vx",
    "vy",
    "angle",
    "angular_vel",
    "left_leg",
    "right_leg",
]


def check_dependencies() -> None:
    """Verify required RL and video packages are importable."""
    checks = [
        ("gymnasium", "pip install gymnasium"),
        ("Box2D", "swig missing: install swig, then pip install 'gymnasium[box2d]'"),
        ("stable_baselines3", "pip install stable-baselines3"),
        ("torch", "pip install torch"),
        ("moviepy", "pip install moviepy"),
    ]
    missing: list[str] = []
    for mod, fix in checks:
        try:
            importlib.import_module(mod)
        except Exception as exc:
            missing.append(f"{mod} ({exc}) -> Fix: {fix}")

    if missing:
        raise RuntimeError("Dependency check failed:\n  - " + "\n  - ".join(missing))


def run_random_demo(steps: int = 10, seed: int = 0) -> None:
    """Run a short random-agent rollout on LunarLander-v3 and print observations."""
    import gymnasium as gym

    env = gym.make("LunarLander-v3")
    obs, _ = env.reset(seed=seed)
    print("LunarLander-v3 random-agent demo (8 observations):")
    print("step | " + " | ".join(f"{name:>11s}" for name in OBS_LABELS))
    for step in range(steps):
        vals = " | ".join(f"{float(v):11.4f}" for v in obs)
        print(f"{step:4d} | {vals}")
        action = env.action_space.sample()
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()
    env.close()


def main() -> int:
    try:
        check_dependencies()
        run_random_demo()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("[setup_check] All dependencies OK and LunarLander-v3 verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI evaluation script (F4) — always evaluates on raw LunarLander-v3 (wrapper OFF)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO

from src.db import sync_variants_from_config, upsert_eval
from src.env import load_config, make_env


def bootstrap_ci(
    values: list[float], n_boot: int = 1000, seed: int = 0
) -> dict[str, float]:
    """Compute mean, 95% bootstrap confidence interval, median, and IQR."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "iqr": 0.0}
    if arr.size == 1:
        val = float(arr[0])
        return {"mean": val, "ci_low": val, "ci_high": val, "iqr": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    q75, q25 = np.percentile(arr, [75, 25])
    return {
        "mean": round(float(arr.mean()), 4),
        "ci_low": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci_high": round(float(np.percentile(boot_means, 97.5)), 4),
        "iqr": round(float(q75 - q25), 4),
    }


def evaluate_model(
    model: PPO,
    seed: int = 0,
    episodes: int = 50,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a trained PPO model on raw LunarLander-v3 (wrapper OFF)."""
    cfg = config or load_config()
    solved_threshold = float(cfg.get("evaluation", {}).get("solved_threshold", 200.0))
    max_steps = int(cfg.get("evaluation", {}).get("max_episode_steps", 1000))

    env = make_env(variant=None, seed=seed, config=cfg)
    scores: list[float] = []
    lengths: list[int] = []
    outcomes: list[str] = []
    episode_details: list[dict[str, Any]] = []

    try:
        for ep_idx in range(episodes):
            obs, _ = env.reset(seed=seed + ep_idx)
            done = False
            ep_reward = 0.0
            ep_len = 0
            last_step_reward = 0.0
            terminated = False
            truncated = False

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(int(action))
                last_step_reward = float(reward)
                ep_reward += last_step_reward
                ep_len += 1
                done = bool(terminated or truncated)

            if truncated or ep_len >= max_steps:
                outcome = "timeout"
            elif terminated and last_step_reward >= 50.0:
                outcome = "landed"
            else:
                outcome = "crashed"

            scores.append(ep_reward)
            lengths.append(ep_len)
            outcomes.append(outcome)
            episode_details.append(
                {
                    "episode": ep_idx,
                    "score": round(ep_reward, 4),
                    "length": ep_len,
                    "outcome": outcome,
                }
            )
    finally:
        env.close()

    mean_score = float(np.mean(scores))
    std_score = float(np.std(scores))
    landing_rate = float(sum(1 for o in outcomes if o == "landed") / len(outcomes))
    hover_rate = float(sum(1 for o in outcomes if o == "timeout") / len(outcomes))
    mean_ep_len = float(np.mean(lengths))

    return {
        "episodes": episodes,
        "mean": round(mean_score, 4),
        "std": round(std_score, 4),
        "landing_rate": round(landing_rate, 4),
        "hover_rate": round(hover_rate, 4),
        "mean_ep_len": round(mean_ep_len, 2),
        "solved": bool(mean_score >= solved_threshold),
        "outcomes": outcomes,
        "episode_details": episode_details,
    }


def eval_run_dir(
    run_dir: str | Path,
    episodes: int,
    config_path: str | Path = "config.yaml",
) -> dict[str, Any]:
    """Load model from run_dir, evaluate wrapper-off, write eval.json, and update SQLite."""
    cfg = load_config(config_path)
    run_path = Path(run_dir)
    model_path = run_path / "model.zip"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    run_cfg_path = run_path / "config.json"
    seed = 0
    if run_cfg_path.exists():
        seed = int(json.loads(run_cfg_path.read_text(encoding="utf-8")).get("seed", 0))

    model = PPO.load(str(model_path), device="cpu")
    result = evaluate_model(model, seed=seed, episodes=episodes, config=cfg)

    eval_path = run_path / "eval.json"
    eval_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    db_path = cfg.get("paths", {}).get("db_path", "results/lab.db")
    sync_variants_from_config(cfg, db_path=db_path)
    upsert_eval(run_path.name, result, db_path=db_path)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained LunarLander-v3 model (wrapper OFF)."
    )
    parser.add_argument("--run", required=True, help="Path to run directory, e.g. runs/R0_s0")
    parser.add_argument("--episodes", type=int, default=50, help="Number of evaluation episodes")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    res = eval_run_dir(args.run, episodes=args.episodes, config_path=args.config)
    run_id = Path(args.run).name
    tag = "SOLVED" if res["solved"] else ("HACK" if res["hover_rate"] >= 0.5 else "FAIL")
    print(
        f"[{run_id}] episodes {res['episodes']} | eval mean {res['mean']:.1f} ± {res['std']:.1f} "
        f"| landing {res['landing_rate']*100:.0f}% | hover {res['hover_rate']*100:.0f}% <- {tag}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

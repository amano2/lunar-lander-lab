"""CLI training script (F3, F7) for PPO on LunarLander-v3."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback

from src.db import insert_train_metrics, sync_variants_from_config, upsert_run
from src.env import get_variant_params, load_config, make_env, make_vec_env
from src.eval import eval_run_dir


class MetricsCSVCallback(BaseCallback):
    """Logs rolling ep_rew_mean and ep_len_mean every `log_freq` timesteps."""

    def __init__(self, csv_path: Path, log_freq: int = 10_000) -> None:
        super().__init__()
        self.csv_path = csv_path
        self.log_freq = max(1, log_freq)
        self._last_logged_step = 0
        self.rows: list[tuple[int, float, float]] = []

    def _on_training_start(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timesteps", "ep_rew_mean", "ep_len_mean"])

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_logged_step >= self.log_freq:
            self._record_row()
            self._last_logged_step = self.num_timesteps
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps > self._last_logged_step:
            self._record_row()

    def _record_row(self) -> None:
        ep_buf = self.model.ep_info_buffer
        if not ep_buf:
            return
        ep_rew_mean = float(np.mean([ep["r"] for ep in ep_buf]))
        ep_len_mean = float(np.mean([ep["l"] for ep in ep_buf]))
        row = (int(self.num_timesteps), round(ep_rew_mean, 4), round(ep_len_mean, 2))
        self.rows.append(row)
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(row)


def train_single(
    variant: str,
    seed: int,
    steps: int | None = None,
    n_envs: int | None = None,
    config_path: str | Path = "config.yaml",
    eval_episodes: int | None = None,
    mission: str | None = None,
    custom_params: dict[str, Any] | None = None,
    run_id_override: str | None = None,
) -> Path:
    """Train PPO for a single (variant, seed), save artifacts, evaluate, and sync DB."""
    cfg = load_config(config_path)
    torch.set_num_threads(1)
    train_cfg = cfg["training"]
    total_timesteps = int(steps if steps is not None else train_cfg["total_timesteps"])
    envs_count = int(n_envs if n_envs is not None else train_cfg.get("n_envs", 4))
    gamma = float(train_cfg.get("gamma", 0.99))
    eval_cfg = cfg.get("evaluation", {})
    final_eval_eps = int(
        eval_episodes if eval_episodes is not None else eval_cfg.get("final_episodes", 50)
    )

    runs_dir = Path(cfg.get("paths", {}).get("runs_dir", "runs"))
    db_path = cfg.get("paths", {}).get("db_path", "results/lab.db")
    run_id = run_id_override or f"{variant}_s{seed}"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    reward_params = (
        dict(custom_params) if custom_params is not None else get_variant_params(cfg, variant)
    )
    run_config: dict[str, Any] = {
        "variant": variant,
        "seed": seed,
        "mission": mission or "calm_moon",
        "algo": train_cfg.get("algo", "PPO"),
        "policy": train_cfg.get("policy", "MlpPolicy"),
        "total_timesteps": total_timesteps,
        "n_envs": envs_count,
        "gamma": gamma,
        "reward": reward_params,
    }
    (run_dir / "config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    started_at = datetime.now(timezone.utc).isoformat()
    sync_variants_from_config(cfg, db_path=db_path)
    upsert_run(
        run_id=run_id,
        variant_id=variant,
        seed=seed,
        total_timesteps=total_timesteps,
        n_envs=envs_count,
        status="running",
        started_at=started_at,
        db_path=db_path,
    )

    vec_env = make_vec_env(
        variant=variant,
        seed=seed,
        n_envs=envs_count,
        config=cfg,
        monitor_dir=run_dir / "monitors",
        mission=mission,
        custom_params=custom_params,
    )

    log_freq = max(1_000, min(10_000, total_timesteps // 10 or 1_000))
    csv_callback = MetricsCSVCallback(csv_path=run_dir / "metrics.csv", log_freq=log_freq)
    eval_freq_cfg = int(train_cfg.get("eval_freq", 50_000))
    eval_eps_cfg = int(train_cfg.get("eval_episodes", 10))
    eval_env = make_env(variant=None, seed=seed + 1000, config=cfg, mission=mission)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(run_dir / "eval_logs"),
        log_path=str(run_dir / "eval_logs"),
        eval_freq=max(1, eval_freq_cfg // envs_count),
        n_eval_episodes=eval_eps_cfg,
        deterministic=True,
        render=False,
        verbose=0,
    )
    callback = CallbackList([csv_callback, eval_callback])

    try:
        model = PPO(
            policy=train_cfg.get("policy", "MlpPolicy"),
            env=vec_env,
            learning_rate=float(train_cfg.get("learning_rate", 3e-4)),
            n_steps=int(train_cfg.get("n_steps", 2048)),
            batch_size=int(train_cfg.get("batch_size", 64)),
            n_epochs=int(train_cfg.get("n_epochs", 10)),
            gamma=gamma,
            ent_coef=float(train_cfg.get("ent_coef", 0.0)),
            seed=seed,
            verbose=0,
            device="cpu",
        )
        model.learn(total_timesteps=total_timesteps, callback=callback)
        model_path = run_dir / "model"
        model.save(str(model_path))
    except Exception:
        upsert_run(
            run_id=run_id,
            variant_id=variant,
            seed=seed,
            total_timesteps=total_timesteps,
            n_envs=envs_count,
            status="failed",
            started_at=started_at,
            finished_at=datetime.now(timezone.utc).isoformat(),
            db_path=db_path,
        )
        eval_env.close()
        vec_env.close()
        raise

    eval_env.close()
    vec_env.close()
    finished_at = datetime.now(timezone.utc).isoformat()
    upsert_run(
        run_id=run_id,
        variant_id=variant,
        seed=seed,
        total_timesteps=total_timesteps,
        n_envs=envs_count,
        status="done",
        started_at=started_at,
        finished_at=finished_at,
        model_path=str(run_dir / "model.zip"),
        db_path=db_path,
    )
    if csv_callback.rows:
        insert_train_metrics(run_id, csv_callback.rows, db_path=db_path)

    eval_res = eval_run_dir(run_dir, episodes=final_eval_eps, config_path=config_path)
    last_ep_rew = csv_callback.rows[-1][1] if csv_callback.rows else float("nan")
    tag = "SOLVED" if eval_res["solved"] else ("HACK" if eval_res["hover_rate"] >= 0.5 else "FAIL")
    print(
        f"[{run_id}] steps {total_timesteps:,} | ep_rew_mean {last_ep_rew:.1f} "
        f"| eval mean {eval_res['mean']:.1f} | landing {eval_res['landing_rate']*100:.0f}% "
        f"| hover {eval_res['hover_rate']*100:.0f}% <- {tag}"
    )
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PPO on LunarLander-v3 with reward wrapper.")
    parser.add_argument(
        "--variant", required=True, choices=["R0", "R1", "R2", "R3"], help="Reward variant"
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--all-seeds", action="store_true", help="Run all seeds listed in config.yaml"
    )
    parser.add_argument(
        "--steps", type=int, default=None, help="Override total_timesteps from config.yaml"
    )
    parser.add_argument("--n-envs", type=int, default=None, help="Override n_envs from config.yaml")
    parser.add_argument(
        "--eval-episodes", type=int, default=None, help="Override final eval episodes"
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seeds = cfg["training"]["seeds"] if args.all_seeds else [args.seed]
    for s in seeds:
        train_single(
            variant=args.variant,
            seed=int(s),
            steps=args.steps,
            n_envs=args.n_envs,
            config_path=args.config,
            eval_episodes=args.eval_episodes,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

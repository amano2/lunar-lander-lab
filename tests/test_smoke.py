"""Smoke tests: 10k-step PPO train, wrapper-off eval, determinism, and SQLite rebuild."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.db import rebuild_db_from_runs
from src.env import load_config
from src.eval import eval_run_dir
from src.train import train_single


def test_smoke_train_eval_determinism_and_db(tmp_path: Path, monkeypatch) -> None:
    cfg = load_config("config.yaml")
    cfg["paths"]["runs_dir"] = str(tmp_path / "runs")
    cfg["paths"]["db_path"] = str(tmp_path / "results" / "lab.db")
    cfg["training"]["n_envs"] = 2

    tmp_cfg = tmp_path / "config.yaml"
    import yaml

    tmp_cfg.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    run_dir = train_single(
        variant="R0",
        seed=0,
        steps=10_000,
        n_envs=2,
        config_path=tmp_cfg,
        eval_episodes=3,
    )

    assert (run_dir / "config.json").exists()
    assert (run_dir / "model.zip").exists()
    assert (run_dir / "metrics.csv").exists()
    assert (run_dir / "eval.json").exists()

    # Determinism check: evaluating twice with same seed yields identical mean score
    res1 = eval_run_dir(run_dir, episodes=3, config_path=tmp_cfg)
    res2 = eval_run_dir(run_dir, episodes=3, config_path=tmp_cfg)
    assert res1["mean"] == res2["mean"]
    assert res1["outcomes"] == res2["outcomes"]

    # SQLite rebuild check
    db_path = Path(cfg["paths"]["db_path"])
    assert db_path.exists()
    rebuilt = rebuild_db_from_runs(cfg, runs_dir=cfg["paths"]["runs_dir"], db_path=db_path)
    assert rebuilt == 1

    with sqlite3.connect(str(db_path)) as conn:
        row = conn.execute("SELECT id, status FROM runs WHERE id = 'R0_s0'").fetchone()
        assert row == ("R0_s0", "done")
        eval_row = conn.execute(
            "SELECT episodes, mean_score FROM eval_summaries WHERE run_id = 'R0_s0'"
        ).fetchone()
        assert eval_row[0] == 3
        assert abs(eval_row[1] - res1["mean"]) < 1e-3

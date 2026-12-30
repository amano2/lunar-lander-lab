"""SQLite backend for Lunar Lander Reward-Shaping Lab (results/lab.db)."""

from __future__ import annotations

import csv
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS reward_variants (
  id          TEXT PRIMARY KEY,
  name        TEXT NOT NULL,
  description TEXT,
  params_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
  id              TEXT PRIMARY KEY,
  variant_id      TEXT NOT NULL REFERENCES reward_variants(id),
  seed            INTEGER NOT NULL,
  algo            TEXT DEFAULT 'PPO',
  total_timesteps INTEGER NOT NULL,
  n_envs          INTEGER,
  started_at      TEXT,
  finished_at     TEXT,
  model_path      TEXT,
  status          TEXT CHECK (status IN ('running','done','failed')),
  UNIQUE (variant_id, seed)
);

CREATE TABLE IF NOT EXISTS train_metrics (
  run_id      TEXT REFERENCES runs(id),
  timesteps   INTEGER,
  ep_rew_mean REAL,
  ep_len_mean REAL,
  PRIMARY KEY (run_id, timesteps)
);

CREATE TABLE IF NOT EXISTS eval_summaries (
  run_id       TEXT PRIMARY KEY REFERENCES runs(id),
  episodes     INTEGER NOT NULL,
  mean_score   REAL,
  std_score    REAL,
  landing_rate REAL,
  hover_rate   REAL,
  mean_ep_len  REAL,
  solved       INTEGER
);

CREATE TABLE IF NOT EXISTS eval_episodes (
  run_id  TEXT REFERENCES runs(id),
  episode INTEGER,
  score   REAL,
  length  INTEGER,
  outcome TEXT CHECK (outcome IN ('landed','crashed','timeout')),
  PRIMARY KEY (run_id, episode)
);

CREATE TABLE IF NOT EXISTS artifacts (
  id      INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id  TEXT REFERENCES runs(id),
  kind    TEXT CHECK (kind IN ('clip','plot','model','config')),
  path    TEXT NOT NULL,
  caption TEXT
);

CREATE TABLE IF NOT EXISTS leaderboard (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  pilot_name TEXT NOT NULL,
  mode       TEXT NOT NULL,
  variant_id TEXT,
  mission    TEXT NOT NULL,
  seed       INTEGER NOT NULL,
  score      REAL NOT NULL,
  steps      INTEGER NOT NULL,
  outcome    TEXT CHECK (outcome IN ('landed','crashed','timeout')),
  created_at TEXT NOT NULL
);
"""


def get_connection(db_path: str | Path = "results/lab.db") -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | Path = "results/lab.db") -> None:
    """Create tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)


def sync_variants_from_config(
    config: dict[str, Any], db_path: str | Path = "results/lab.db"
) -> None:
    """Idempotently upsert reward_variants from config.yaml."""
    init_db(db_path)
    variants = dict(config.get("reward_variants", {}))
    if "CUSTOM" not in variants:
        variants["CUSTOM"] = {
            "name": "Custom Sandbox",
            "description": "User-tuned reward formula from Mission Control.",
            "params": {},
        }
    with get_connection(db_path) as conn:
        for vid, vcfg in variants.items():
            conn.execute(
                """
                INSERT OR REPLACE INTO reward_variants (id, name, description, params_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    vid,
                    vcfg.get("name", vid),
                    vcfg.get("description", ""),
                    json.dumps(vcfg.get("params", {})),
                ),
            )


def upsert_run(
    run_id: str,
    variant_id: str,
    seed: int,
    total_timesteps: int,
    n_envs: int,
    status: str,
    algo: str = "PPO",
    started_at: str | None = None,
    finished_at: str | None = None,
    model_path: str | None = None,
    db_path: str | Path = "results/lab.db",
) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO runs
              (id, variant_id, seed, algo, total_timesteps, n_envs,
               started_at, finished_at, model_path, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                variant_id,
                seed,
                algo,
                total_timesteps,
                n_envs,
                started_at,
                finished_at,
                model_path,
                status,
            ),
        )


def insert_train_metrics(
    run_id: str,
    rows: list[tuple[int, float, float]],
    db_path: str | Path = "results/lab.db",
) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO train_metrics (run_id, timesteps, ep_rew_mean, ep_len_mean)
            VALUES (?, ?, ?, ?)
            """,
            [(run_id, ts, rew, length) for ts, rew, length in rows],
        )


def upsert_eval(
    run_id: str,
    eval_data: dict[str, Any],
    db_path: str | Path = "results/lab.db",
) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO eval_summaries
              (run_id, episodes, mean_score, std_score, landing_rate,
               hover_rate, mean_ep_len, solved)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                int(eval_data["episodes"]),
                float(eval_data["mean"]),
                float(eval_data["std"]),
                float(eval_data["landing_rate"]),
                float(eval_data["hover_rate"]),
                float(eval_data["mean_ep_len"]),
                1 if eval_data.get("solved", eval_data["mean"] >= 200.0) else 0,
            ),
        )
        ep_rows = eval_data.get("episode_details", [])
        if ep_rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO eval_episodes (run_id, episode, score, length, outcome)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        int(ep["episode"]),
                        float(ep["score"]),
                        int(ep["length"]),
                        ep["outcome"],
                    )
                    for ep in ep_rows
                ],
            )


def insert_artifact(
    run_id: str | None,
    kind: str,
    path: str,
    caption: str = "",
    db_path: str | Path = "results/lab.db",
) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM artifacts WHERE path = ? AND kind = ?", (path, kind))
        conn.execute(
            "INSERT INTO artifacts (run_id, kind, path, caption) VALUES (?, ?, ?, ?)",
            (run_id, kind, path, caption),
        )


def insert_leaderboard_entry(
    pilot_name: str,
    mode: str,
    mission: str,
    seed: int,
    score: float,
    steps: int,
    outcome: str,
    variant_id: str | None = None,
    db_path: str | Path = "results/lab.db",
) -> int:
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO leaderboard
              (pilot_name, mode, variant_id, mission, seed, score, steps, outcome, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pilot_name,
                mode,
                variant_id,
                mission,
                int(seed),
                float(score),
                int(steps),
                outcome,
                created_at,
            ),
        )
        return int(cur.lastrowid or 0)


def get_leaderboard(
    limit: int = 25,
    mission: str | None = None,
    db_path: str | Path = "results/lab.db",
) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        if mission:
            rows = conn.execute(
                """
                SELECT id, pilot_name, mode, variant_id, mission,
                       seed, score, steps, outcome, created_at
                FROM leaderboard WHERE mission = ?
                ORDER BY score DESC, steps ASC LIMIT ?
                """,
                (mission, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, pilot_name, mode, variant_id, mission,
                       seed, score, steps, outcome, created_at
                FROM leaderboard
                ORDER BY score DESC, steps ASC LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


def rebuild_db_from_runs(
    config: dict[str, Any],
    runs_dir: str | Path = "runs",
    db_path: str | Path = "results/lab.db",
) -> int:
    """Rebuild SQLite tables idempotently from the runs/ directory."""
    sync_variants_from_config(config, db_path)
    runs_path = Path(runs_dir)
    if not runs_path.exists():
        return 0

    count = 0
    for run_dir in sorted(runs_path.iterdir()):
        if not run_dir.is_dir():
            continue
        cfg_file = run_dir / "config.json"
        if not cfg_file.exists():
            continue
        run_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        run_id = run_dir.name
        model_file = run_dir / "model.zip"
        upsert_run(
            run_id=run_id,
            variant_id=run_cfg["variant"],
            seed=int(run_cfg["seed"]),
            total_timesteps=int(run_cfg["total_timesteps"]),
            n_envs=int(run_cfg.get("n_envs", 4)),
            status="done" if model_file.exists() else "failed",
            algo=run_cfg.get("algo", "PPO"),
            model_path=str(model_file) if model_file.exists() else None,
            db_path=db_path,
        )

        metrics_file = run_dir / "metrics.csv"
        if metrics_file.exists():
            rows: list[tuple[int, float, float]] = []
            with metrics_file.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    rows.append(
                        (
                            int(row["timesteps"]),
                            float(row["ep_rew_mean"]),
                            float(row["ep_len_mean"]),
                        )
                    )
            if rows:
                insert_train_metrics(run_id, rows, db_path=db_path)

        eval_file = run_dir / "eval.json"
        if eval_file.exists():
            eval_data = json.loads(eval_file.read_text(encoding="utf-8"))
            upsert_eval(run_id, eval_data, db_path=db_path)

        count += 1
    return count

# Backend Schema

No server needed. Source of truth is a file tree plus a local SQLite DB (`results/lab.db`) for the viewer. Everything can be rebuilt from `runs/`.

## 1. SQLite
```sql
CREATE TABLE reward_variants (
  id          TEXT PRIMARY KEY,           -- R0..R3
  name        TEXT NOT NULL,
  description TEXT,
  params_json TEXT NOT NULL               -- weights, fee, thresholds
);

CREATE TABLE runs (
  id              TEXT PRIMARY KEY,       -- e.g. R2_s0
  variant_id      TEXT NOT NULL REFERENCES reward_variants(id),
  seed            INTEGER NOT NULL,
  algo            TEXT DEFAULT 'PPO',
  total_timesteps INTEGER NOT NULL,
  n_envs          INTEGER,
  started_at      TEXT, finished_at TEXT,
  model_path      TEXT,
  status          TEXT CHECK (status IN ('running','done','failed')),
  UNIQUE (variant_id, seed)
);

CREATE TABLE train_metrics (
  run_id TEXT REFERENCES runs(id),
  timesteps INTEGER,
  ep_rew_mean REAL, ep_len_mean REAL,
  PRIMARY KEY (run_id, timesteps)
);

CREATE TABLE eval_summaries (
  run_id TEXT PRIMARY KEY REFERENCES runs(id),
  episodes INTEGER NOT NULL,
  mean_score REAL, std_score REAL,
  landing_rate REAL, hover_rate REAL,     -- hover = hit 1000-step cap
  mean_ep_len REAL,
  solved INTEGER                           -- mean_score >= 200
);

CREATE TABLE eval_episodes (
  run_id TEXT REFERENCES runs(id),
  episode INTEGER,
  score REAL, length INTEGER,
  outcome TEXT CHECK (outcome IN ('landed','crashed','timeout')),
  PRIMARY KEY (run_id, episode)
);

CREATE TABLE artifacts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT REFERENCES runs(id),
  kind TEXT CHECK (kind IN ('clip','plot','model','config')),
  path TEXT NOT NULL, caption TEXT
);
```

## 2. File formats
`runs/<id>/config.json`
```json
{"variant":"R2","seed":0,"total_timesteps":1000000,"n_envs":4,
 "reward":{"upright_angle":0.2,"slow_speed":0.2,"bonus":1.0,"time_fee":0.0}}
```
`runs/<id>/eval.json`
```json
{"episodes":50,"mean":41.3,"std":88.2,"landing_rate":0.04,"hover_rate":0.92,"outcomes":["timeout","timeout","crashed"]}
```

## 3. Rules
- Eval rows always come from the wrapper-off env.
- Insert train_metrics from SB3 monitor/TensorBoard logs.
- Re-ingest is idempotent (`INSERT OR REPLACE`).

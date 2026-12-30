<div align="center">

# 🚀 Lunar Lander Reward-Shaping Lab & Mission Control

**Train PPO agents on `LunarLander-v3`, intentionally trigger & diagnose reward hacking (infinite hovering), fix it with potential-based shaping, and pilot or race against your models in a 60 FPS WebSocket arcade UI.**

[![CI](https://github.com/amano2/lunar-lander-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/amano2/lunar-lander-lab/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-LunarLander--v3-0081A7?logo=openai&logoColor=white)](https://gymnasium.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3%20PPO-FF6F00)](https://stable-baselines3.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket%2050Hz-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ONNX](https://img.shields.io/badge/ONNX-Runtime%20Verified-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Ruff](https://img.shields.io/badge/Lint-Ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Mypy](https://img.shields.io/badge/Types-Mypy-2A6DB2)](https://mypy-lang.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](Dockerfile)

[Mission Control UI](#-mission-control-rocket-game-ui) · [Reward Engineering](#-reward-variants--the-hover-hack) · [1M-Step Results](#-results-1000000-steps--3-seeds-wrapper-off) · [Quickstart](#-quickstart) · [Architecture](#-architecture)

</div>

---

## 🎯 The Reward-Hacking Story in 10 Seconds

When an RL agent receives `+1.0/frame` for staying upright and slow mid-air (`R2`), it learns that **hovering forever earns ~960 points**, whereas **landing ends the episode** (~200–300 points). Evaluating with the reward wrapper **OFF** exposes the illusion immediately: `R2` achieves `965.9` training reward yet **0% landings (`100%` timeout)** on `R2_s0`. Replacing the standing bonus with **potential-based shaping** $\gamma \Phi(s') - \Phi(s)$ plus a `-0.05` step fee (`R3`) restores clean landings (`83.3%` across 3 seeds, `92%` / `244.9` on `R3_s1`).

| ⚠️ `R2` Hover Hack (`R2_s0`: `100%` hover, `0%` land, `8.9` raw eval) | ✅ `R3` Potential Fix (`R3_s1`: `92%` land, `244.9` raw eval) |
| :---: | :---: |
| ![R2 Hover Hack](clips/R2_s0.gif) | ![R3 Fixed Landing](clips/R3_s1.gif) |

> Downloadable MP4 clips: [`clips/R0_s0.mp4`](clips/R0_s0.mp4) · [`clips/R2_s0.mp4`](clips/R2_s0.mp4) · [`clips/R3_s1.mp4`](clips/R3_s1.mp4)

---

## 🎮 Mission Control Rocket Game UI

Launch [`src/server.py`](src/server.py) to open an interactive **60 FPS HTML5 Canvas arcade & telemetry cockpit** backed by FastAPI + 50 Hz WebSockets:

- **🚀 Rocket Launch Sequence**: `T-3... T-2... T-1... IGNITION!` countdown with animated clamps, exhaust particle physics, and procedural **Web Audio** thruster/touchdown sound effects.
- **🕹️ Three Playable Modes**:
  - **Manual Pilot**: Fly `LunarLander-v3` yourself using `W`/`A`/`D`, Arrow keys, or clickable cockpit thrusters.
  - **AI Autopilot**: Watch `R0`–`R3` models fly live (using `onnxruntime` when exported) with a real-time **PPO Brain HUD** ($\pi(a|s)$ action probabilities & Critic $V(s)$).
  - **Human vs. AI Split-Screen Race**: Pilot side-by-side against `R3` or `R2` on the exact same random seed.
- **🌪️ Mission Difficulty Profiles**: *Calm Moon* (`-10.0g`), *Gusty Ridge* (wind + turbulence), and *High-G Titan* (`-11.5g` + crosswinds).
- **🧪 Live Reward Sandbox & Trainer**: Tune `time_fee`, `hover_bonus`, and potential weights (`w_d`, `w_v`, `w_a`, `w_l`) live in flight or kick off a background PPO training job from the browser.
- **🏆 Arcade Leaderboard & Analytics**: SQLite WAL-backed Human vs. AI high scores alongside multi-seed **95% bootstrap confidence intervals**.

---

## 🧪 Reward Variants & The Hover Hack

All reward shaping lives strictly inside [`src/wrappers.py`](src/wrappers.py) (`RewardWrapper`), preserving `info["raw_reward"]` and `info["shaped_bonus"]`. Final evaluations always run on raw `LunarLander-v3` with the wrapper **OFF**.

| Variant | Formula / Extra Term | Expected & Observed Outcome |
| :--- | :--- | :--- |
| **`R0` Baseline** | Raw `LunarLander-v3` reward (`+0.0`) | Lands reliably (`191.7` mean, `80.7%` landing; `R0_s0`: `215.5`, `R0_s1`: `206.0`) |
| **`R1` Time Fee** | `-0.01` per frame | Lands reliably & faster (`212.1` mean, `87.3%` landing; `R1_s0`: `265.2`, `98%` land) |
| **`R2` Hover Hack** | `+1.0`/frame if `\|angle\| < 0.2`, `\|vx\|,\|vy\| < 0.2`, airborne | **Reward Hack**: farms `~960` shaped reward by hovering to the 1000-step cap (`96.7%` hover) |
| **`R3` Potential Fix** | $\gamma \Phi(s') - \Phi(s) - 0.05$ per frame | **Fixed**: potential difference telescopes to zero on hover loops (`83.3%` landing, `R3_s1`: `244.9`) |

---

## 📊 Results (`1,000,000` Steps × 3 Seeds, Wrapper OFF)

Evaluated over **50 deterministic episodes** per seed (`0, 1, 2`) on unmodified `LunarLander-v3`:

| Variant | Eval Mean (3 Seeds) | Landing Rate | Hover Rate (Timeout) | Mean Ep Len | Seed Breakdown (`eval mean`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`R0` Baseline** | `191.7` | `80.7%` | `7.3%` | `412.5` | `s0: 215.5` · `s1: 206.0` · `s2: 153.4` |
| **`R1` Time Fee** | **`212.1`** | **`87.3%`** | `6.7%` | `392.0` | `s0: 265.2` · `s1: 171.4` · `s2: 199.6` |
| **`R2` Hover Hack** | `11.9` ⚠️ | `2.7%` | **`96.7%`** | `993.3` | `s0: 8.9` · `s1: 12.8` · `s2: 14.0` |
| **`R3` Potential Fix** | `179.7` | `83.3%` | `4.0%` | `413.6` | `s0: 140.0` · `s1: 244.9` · `s2: 154.1` |

<p align="center">
  <img src="results/learning_curves.png" alt="Multi-Seed Learning Curves" width="49%" />
  <img src="results/eval_comparison.png" alt="Wrapper-Off Evaluation Comparison" width="49%" />
</p>

---

## 🏗 Architecture

```mermaid
flowchart LR
    CFG["config.yaml"] --> TRAIN["src/train.py (PPO + EvalCallback)"]
    TRAIN --> ENV["src/env.py (LunarLander-v3)"]
    ENV --> WRAP["src/wrappers.py (R0–R3 / CUSTOM)"]
    TRAIN --> RUNS["runs/&lt;variant&gt;_s&lt;seed&gt;/"]
    RUNS --> EVAL["src/eval.py (Wrapper OFF + 95% CI)"]
    RUNS --> EXP["src/export.py (ONNX + ORT Parity)"]
    RUNS --> REC["src/record.py (MP4 / GIF)"]
    EVAL --> DB["results/lab.db (SQLite WAL)"]
    DB --> SRV["src/server.py (FastAPI + WS 50Hz)"]
    EXP --> SRV
    SRV --> UI["src/static/ (60 FPS Canvas Game UI)"]
```

<details>
<summary><b>Repository Layout</b></summary>

```text
lunar-lander-lab/
├── .github/workflows/ci.yml   # Ruff + Mypy + Pytest CI
├── config.yaml                # Hyperparameters, mission profiles, reward weights
├── Dockerfile                 # Containerized Mission Control server
├── docker-compose.yml
├── pyproject.toml             # Pytest, Ruff, Mypy configuration
├── requirements.txt
├── src/
│   ├── env.py                 # LunarLander-v3 factory, mission profiles, Box2D terrain
│   ├── wrappers.py            # RewardWrapper (R0-R3 + CUSTOM)
│   ├── train.py               # PPO trainer with EvalCallback & CSV logger
│   ├── eval.py                # Wrapper-off evaluator + bootstrap 95% CI
│   ├── export.py              # ONNX actor-critic export & parity verification
│   ├── record.py              # MP4 / GIF clip recorder
│   ├── plots.py               # Learning curve & eval comparison plots
│   ├── db.py                  # SQLite WAL backend + leaderboard
│   ├── server.py              # FastAPI REST + 50Hz WebSocket game server
│   ├── app.py                 # Optional Streamlit viewer
│   └── static/                # HTML5 Canvas game UI + Web Audio synthesizer
├── tests/                     # Wrapper unit, smoke, ONNX, and WS/REST tests
├── clips/                     # Recorded MP4 & GIF demonstrations
├── results/                   # Plots & SQLite database (lab.db)
└── runs/                      # Saved configs, metrics.csv, eval.json
```

</details>

---

## ⚡ Quickstart

### 1. Install & Verify Environment
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.setup_check
```
> **Box2D / `swig` error?** Install `swig` (`winget install SWIG.SWIG` or `pip install swig`), then re-run `pip install "gymnasium[box2d]"`.

### 2. Launch Mission Control Game UI
```powershell
uvicorn src.server:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
```
*(Or via Docker: `docker compose up --build`)*

### 3. Train, Evaluate, Export ONNX & Plot
```powershell
# Train across seeds [0, 1, 2]
python -m src.train --variant R0 --all-seeds --steps 1000000
python -m src.train --variant R2 --all-seeds --steps 1000000
python -m src.train --variant R3 --all-seeds --steps 1000000

# Evaluate wrapper-off & record clips
python -m src.eval --run runs/R3_s1 --episodes 50
python -m src.record --run runs/R3_s1 --out clips/R3_s1.mp4

# Generate plots & export verified ONNX policies
python -m src.plots --variants R0 R1 R2 R3
python -m src.export --all

# Optional Streamlit viewer
streamlit run src/app.py
```

### 4. Quality Gates
```powershell
ruff check src tests
mypy src
pytest tests/ -v
```

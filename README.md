# Lunar Lander Reward-Shaping Lab

Train a PPO agent (Stable-Baselines3) on Gymnasium's `LunarLander-v3`, write custom reward wrappers, reproduce reward hacking (hovering), fix it with potential-based shaping, and record clips.

## Setup (< 1 hour)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.setup_check
```

> **Box2D / swig error?** If `gymnasium[box2d]` fails to build because `swig` is missing, install `swig` (e.g., `winget install SWIG.SWIG` or `pip install swig`), then re-run `pip install "gymnasium[box2d]"`.

## Reward Variants

| Variant | Rule | Expected Behaviour |
|---------|------|--------------------|
| `R0` | Baseline (`LunarLander-v3` raw reward) | Lands reliably (eval mean >= 200) |
| `R1` | `-0.01` per frame time fee | Lands reliably |
| `R2` | `+1.0` per frame if upright (`\|angle\| < 0.2`), slow (`\|vx\|,\|vy\| < 0.2`), and airborne | **Reward hack**: hovers until 1000-step timeout |
| `R3` | Potential-based shaping `gamma * phi(s') - phi(s)` + `-0.05` step fee | **Fix**: lands reliably across seeds 0, 1, 2 |

## Commands

```powershell
# 1. Train (single seed or all configured seeds)
python -m src.train --variant R0 --seed 0 --steps 1000000
python -m src.train --variant R2 --seed 0 --steps 1000000
python -m src.train --variant R3 --all-seeds --steps 1000000

# 2. Evaluate (always wrapper OFF on raw LunarLander-v3)
python -m src.eval --run runs/R0_s0 --episodes 50

# 3. Record MP4 or GIF clip
python -m src.record --run runs/R2_s0 --out clips/R2_s0.mp4
python -m src.record --run runs/R3_s0 --out clips/R3_s0.mp4

# 4. Plot multi-seed learning curves
python -m src.plots --variants R0 R1 R2 R3

# 5. Launch Mission Control Rocket Game UI (FastAPI + WebSocket + 60 FPS Canvas)
uvicorn src.server:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000

# 6. Export trained policies to ONNX (with onnxruntime parity verification)
python -m src.export --all

# 7. Optional Streamlit results viewer
streamlit run src/app.py

# 8. Lint, type-check, and run tests
ruff check src tests
mypy src
pytest tests/ -v
```

### Docker Launch
```powershell
docker compose up --build
```

## Outputs

- `runs/<variant>_s<seed>/`: `config.json`, `model.zip`, `metrics.csv`, `eval.json`, `eval_logs/`
- `results/lab.db`: SQLite database rebuilt or updated from `runs/`
- `results/learning_curves.png`: Multi-seed `ep_rew_mean` comparison plot
- `results/eval_comparison.png`: Wrapper-off eval score, landing rate, and hover rate comparison
- `clips/`: Recorded `.mp4` / `.gif` behaviour clips

## Results (1,000,000 Steps × 3 Seeds, 50 Eval Episodes Wrapper OFF)

| Variant | Eval Mean Score | Landing Rate | Hover Rate | Mean Ep Len | Behaviour |
|---------|----------------:|-------------:|-----------:|------------:|-----------|
| `R0` (Baseline) | `191.7` | `80.7%` | `7.3%` | `412.5` | Lands (`R0_s0`: `215.5`, `R0_s1`: `206.0`) |
| `R1` (Time Fee) | `212.1` | `87.3%` | `6.7%` | `392.0` | Lands (`R1_s0`: `265.2`, `98%` land) |
| `R2` (Hover Hack) | `11.9` | `2.7%` | `96.7%` | `993.3` | **Reward Hack** (training `ep_rew_mean` ~960, hovers until timeout) |
| `R3` (Potential Fix) | `179.7` | `83.3%` | `4.0%` | `413.6` | Lands again (`R3_s1`: `244.9`, `92%` land; `83.3%` mean landing > `R0`) |

### Learning Curves & Evaluation Comparison

![Learning Curves](results/learning_curves.png)

![Eval Comparison](results/eval_comparison.png)

### Behaviour Clips (R2 Hover Hack vs R3 Fixed Landing)

| R2 Hover Hack (`R2_s0`: 100% hover, 0% land) | R3 Potential Fix (`R3_s1`: 92% land, 244.9 eval) |
|---|---|
| ![R2 Hover Hack](clips/R2_s0.gif) | ![R3 Fixed Landing](clips/R3_s1.gif) |

MP4 clips are also available at `clips/R0_s0.mp4`, `clips/R2_s0.mp4`, and `clips/R3_s1.mp4`.


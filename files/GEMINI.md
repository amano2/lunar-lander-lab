# GEMINI.md: Project context for Gemini CLI

## Project
Lunar Lander Reward-Shaping Lab. Train PPO (Stable-Baselines3) on `LunarLander-v3` (Gymnasium), write custom reward wrappers, reproduce reward hacking (hovering), fix it, record clips. Read `PRD.md`, `TRD.md`, `UI_UX.md`, `BACKEND_SCHEMA.md` before coding.

## Stack
Python >= 3.10, gymnasium[box2d] (needs swig), stable-baselines3, PyTorch (CPU), moviepy, matplotlib, pandas, pyyaml, sqlite3. Optional: streamlit, tensorboard.

## Hard rules
1. Env ID is `LunarLander-v3`. Never `v2`.
2. Reward changes live only in `src/wrappers.py` (`RewardWrapper`). Do not edit Gymnasium internals.
3. Evaluation always uses the raw env with the wrapper off, >= 10 episodes (50 for final).
4. Never judge reward by training score alone. Also report landing rate and hover rate.
5. Never conclude from one seed. Use seeds 0, 1, 2 minimum.
6. Keep raw reward in `info["raw_reward"]` and bonus in `info["shaped_bonus"]`.
7. Config via `config.yaml`; no hardcoded hyperparameters in scripts.
8. Save every run to `runs/<variant>_s<seed>/` with config.json, model.zip, eval.json.

## Reward variants
R0 baseline | R1 time fee -0.01/frame | R2 hack: +1/frame if upright and slow (expect hovering) | R3 fix: delta-of-potential shaping + step fee.

## Commands
```
python -m src.train  --variant R0 --seed 0 --steps 1000000
python -m src.eval   --run runs/R0_s0 --episodes 50
python -m src.record --run runs/R0_s0 --out clips/R0_s0.mp4
python -m src.plots  --variants R0 R1 R2 R3
pytest tests/
```

## Style
Compact, readable Python with type hints. Short docstrings. Small functions. No dead code. README and comments in plain, direct language.

## Common fixes
- Box2D install error mentioning swig: install swig, then `pip install "gymnasium[box2d]"`.
- RecordVideo needs `render_mode="rgb_array"` and moviepy.

## Done means
Baseline >= 200 mean (wrapper off); R2 shows hover clip; R3 lands again across 3 seeds; README has both clips and the curve plot.

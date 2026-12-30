# TRD: Lunar Lander Reward-Shaping Lab

## 1. Stack
- Python >= 3.10, venv
- `gymnasium[box2d]` (needs `swig`), `stable-baselines3`, PyTorch (via SB3)
- `moviepy` (RecordVideo/GIF), `matplotlib`, `pandas`, `pyyaml`
- Optional: `streamlit`, `tensorboard`
- CPU only.

## 2. Environment
- ID: `LunarLander-v3`, discrete actions: 0 noop, 1 left engine, 2 main, 3 right engine.
- 50 FPS; obs (8): x, y, vx, vy, angle, angular vel, left leg contact, right leg contact.
- Built-in reward: shaping = -100*dist - 100*speed - 100*|angle| + 10*legs; per-frame reward = delta shaping - 0.3 (main) / -0.03 (side); terminal +100 land / -100 crash.
- Truncation at 1000 frames.

## 3. Architecture
```
config.yaml -> train.py -> make_env(variant) -> RewardWrapper(Env) -> PPO
                                   |                                  |
                              eval.py (wrapper OFF)             models/*.zip
                                   |                                  |
                             results.json/db  <- record.py -> clips/*.mp4|gif
```

## 4. Reward wrapper
`RewardWrapper(gym.Wrapper)`: `step()` calls inner env, gets `(obs, r, term, trunc, info)`, returns `r + extra(obs, action, term)`. Keep raw reward in `info["raw_reward"]` and the bonus in `info["shaped_bonus"]`.

| Variant | Extra term | Expected |
|---------|-----------|----------|
| R0 baseline | none | lands |
| R1 time fee | -0.01 per frame | lands |
| R2 hack | +1 per frame if |angle|<0.2 and |vx|,|vy|<0.2 (not on ground) | hovers (1000 pts max vs <=300 fuel; landing ends payments) |
| R3 fix | potential-based: gamma*phi(s') - phi(s), plus -0.05 per frame | lands |

R3 sketch: `phi(s) = -(w_d*dist + w_v*speed + w_a*|angle|) + w_l*legs`; reward only the change in phi (no standing payment), plus a step fee so waiting costs.

## 5. Training config (default)
```yaml
algo: PPO
policy: MlpPolicy      # 2x64
total_timesteps: 1_000_000
n_envs: 4              # 8 if CPU allows
seeds: [0, 1, 2]
eval_freq: 50_000
eval_episodes: 10
```
Reference: ~20 min per 1M steps on Colab; time local runs.

## 6. Evaluation protocol
- Load model, build raw env (no wrapper), deterministic policy, >= 10 episodes (use 50 for final).
- Report mean, std, landing rate (terminal +100 / legs down and not crashed), mean episode length.
- Also record "hover score": fraction of episodes hitting the 1000-step truncation.
- Solved = mean >= 200.

## 7. Repo layout
```
lunar-lander-lab/
  README.md  GEMINI.md  config.yaml  requirements.txt
  src/ env.py wrappers.py train.py eval.py record.py plots.py
  runs/<run_id>/ {config.json, model.zip, metrics.csv, eval.json}
  clips/  results/  notebooks/  tests/
```

## 8. Testing
- Unit: wrapper returns raw reward when variant=R0; R2 bonus only when upright+slow.
- Smoke: 10k-step train finishes; eval script runs.
- Determinism: same seed -> same eval within tolerance.

## 9. Known issues
- swig error -> install swig then re-install box2d extra.
- v2 vs v3 naming.
- RecordVideo needs `render_mode="rgb_array"` + moviepy.

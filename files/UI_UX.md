# UI/UX Spec

The core is CLI + notebooks. UI is minimal: terminal UX (P0) and an optional Streamlit viewer (P2).

## 1. CLI UX (P0)
```
python -m src.train --variant R2 --seed 0 --steps 1000000
python -m src.eval  --run runs/R2_s0 --episodes 50
python -m src.record --run runs/R2_s0 --out clips/R2_s0.mp4
python -m src.plots --variants R0 R1 R2 R3
```
Principles: sensible defaults, one-line summary at end of every command, errors say the fix ("swig missing: install swig, then pip install 'gymnasium[box2d]'").

Output example:
```
[R2_s0] steps 1,000,000 | ep_rew_mean 612.4 | eval mean 41.3 | landing 4% | hover 92%  <- HACK
```

## 2. Streamlit viewer (P2)
Sidebar: variant multiselect, seed multiselect, metric (ep_rew_mean / eval mean / landing rate).

Pages:
1. **Overview**: 4 cards (one per variant) with mean score, landing rate, hover rate, status badge (Solved / Hacked / Failed).
2. **Curves**: line chart ep_rew_mean vs steps, seeds as faint lines, mean bold.
3. **Clips**: side-by-side video players (e.g., R2 hover vs R3 landing) with caption showing eval stats.
4. **Reward lab**: table of reward terms and weights per variant; shows the formula and the "why it hacks" note.

Layout: single column on mobile, 2x2 grid on desktop. Colour semantics: green solved, red hacked, amber failed. Always show raw score and landing rate together (score alone is misleading).

## 3. Accessibility
Status uses icon + text, not colour alone. Videos have captions. Charts have legends and markers.

## 4. Empty/error states
- No runs: "No runs yet. Run `train.py` first."
- Missing clip: show "Record clip" command.

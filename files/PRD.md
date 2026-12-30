# PRD: Lunar Lander Reward-Shaping Lab

## 1. Summary
Train a PPO agent to land in Gymnasium's LunarLander-v3, then write custom reward rules, deliberately break them (reward hacking: the rocket hovers), fix them, and record both behaviours. Output is a resume-ready project: landing clip, hover clip, reward code, results write-up.

## 2. Goals
- G1: Baseline PPO lands reliably (mean score >= 200 over >= 10 eval episodes, wrapper off).
- G2: Custom reward wrapper that still lands (small per-frame time charge).
- G3: Reproduce reward hacking with the "+1 per upright-and-slow frame" rule.
- G4: Fix it with delta-based shaping + per-frame fee; show it lands again.
- G5: Package evidence: clips, curves, code, short write-up.

## 3. Non-goals
No GPU requirement, no custom physics, no multi-agent, no hosted service. Dashboard is optional.

## 4. Users
- Primary: me (student/job seeker) building a portfolio piece.
- Secondary: recruiters/reviewers reading the repo and watching clips in ~2 minutes.

## 5. Requirements
| ID | Requirement | Priority |
|----|-------------|----------|
| F1 | Env setup script; import check for gymnasium, box2d, SB3 | P0 |
| F2 | Random-agent demo that prints the 8 observation values | P0 |
| F3 | PPO training (MlpPolicy), configurable steps/seed, saves model | P0 |
| F4 | Evaluation script: N episodes, wrapper off, mean/std/success rate | P0 |
| F5 | Video/GIF recording of any saved model | P0 |
| F6 | Reward wrapper with switchable variants (R0-R3) | P0 |
| F7 | Multi-seed runner (>= 3 seeds per variant) | P1 |
| F8 | Comparison plot: ep_rew_mean curves per variant | P1 |
| F9 | Streamlit results viewer | P2 |

## 6. Success metrics
- Baseline: mean >= 200 over >= 10 episodes.
- R2 (hack): training score rises while landing rate drops and clip shows hovering.
- R3 (fix): mean >= 200 and landing rate comparable to baseline, across >= 3 seeds.
- Repo reproducible from README in < 1 hour setup.

## 7. Milestones
1. Setup + random agent (day 1, < 1h + 20m)
2. Baseline train + eval + clip (day 1, ~1h)
3. Wrapper R1 time penalty (day 1-2)
4. R2 hack + R3 fix, multi-seed (day 2)
5. Write-up, README, clips (day 2-3)

## 8. Risks
| Risk | Mitigation |
|------|-----------|
| Box2D install fails (swig) | Install swig first, then `gymnasium[box2d]` |
| Tutorials use v2 | Use `LunarLander-v3` only |
| One lucky run | >= 3 seeds before concluding |
| Hack doesn't appear on first run | Retrain with other seeds / more steps |
| Bonus flatters score | Always evaluate with wrapper off |

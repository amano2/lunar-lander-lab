"""CLI video/GIF recording script (F5) for any saved LunarLander-v3 model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

from src.db import insert_artifact
from src.env import load_config, make_env


def record_clip(
    run_dir: str | Path,
    out_path: str | Path,
    episodes: int = 1,
    config_path: str | Path = "config.yaml",
) -> Path:
    """Record deterministic rollout(s) of a saved model on raw LunarLander-v3."""
    cfg = load_config(config_path)
    run_path = Path(run_dir)
    model_path = run_path / "model.zip"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    seed = 0
    cfg_file = run_path / "config.json"
    if cfg_file.exists():
        seed = int(json.loads(cfg_file.read_text(encoding="utf-8")).get("seed", 0))

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_file.parent / f"_tmp_{run_path.name}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    model = PPO.load(str(model_path), device="cpu")
    raw_env = make_env(variant=None, seed=seed, config=cfg, render_mode="rgb_array")
    env = RecordVideo(
        raw_env,
        video_folder=str(tmp_dir),
        episode_trigger=lambda ep: True,
        name_prefix=run_path.name,
    )

    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = env.step(int(action))
                done = bool(terminated or truncated)
    finally:
        env.close()

    recorded = sorted(tmp_dir.glob("*.mp4"))
    if not recorded:
        raise RuntimeError(f"No video produced in {tmp_dir}. Ensure moviepy is installed.")

    src_mp4 = recorded[0]
    if out_file.suffix.lower() == ".gif":
        from moviepy import VideoFileClip

        with VideoFileClip(str(src_mp4)) as clip:
            clip.write_gif(str(out_file), fps=30)
    else:
        src_mp4.replace(out_file)

    for leftover in tmp_dir.glob("*"):
        leftover.unlink(missing_ok=True)
    tmp_dir.rmdir()

    db_path = cfg.get("paths", {}).get("db_path", "results/lab.db")
    insert_artifact(
        run_id=run_path.name,
        kind="clip",
        path=str(out_file),
        caption=f"Clip for {run_path.name}",
        db_path=db_path,
    )
    return out_file


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Record MP4 or GIF clip of a trained LunarLander-v3 model."
    )
    parser.add_argument("--run", required=True, help="Path to run directory, e.g. runs/R2_s0")
    parser.add_argument("--out", required=True, help="Output file path (.mp4 or .gif)")
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to record")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    out = record_clip(args.run, args.out, episodes=args.episodes, config_path=args.config)
    print(f"[{Path(args.run).name}] recorded clip -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

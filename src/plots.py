"""CLI plotting script (F8) for multi-seed ep_rew_mean learning curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.db import insert_artifact
from src.env import load_config

VARIANT_COLORS = {
    "R0": "#1f77b4",
    "R1": "#ff7f0e",
    "R2": "#d62728",
    "R3": "#2ca02c",
}


def plot_learning_curves(
    variants: list[str],
    runs_dir: str | Path = "runs",
    out_path: str | Path = "results/learning_curves.png",
    config_path: str | Path = "config.yaml",
) -> Path:
    """Plot ep_rew_mean vs timesteps across seeds for each variant."""
    cfg = load_config(config_path)
    runs_path = Path(runs_dir)
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    plotted_any = False

    for variant in variants:
        color = VARIANT_COLORS.get(variant, "#333333")
        seed_dfs: list[pd.DataFrame] = []
        for run_dir in sorted(runs_path.glob(f"{variant}_s*")):
            metrics_file = run_dir / "metrics.csv"
            if not metrics_file.exists():
                continue
            df = pd.read_csv(metrics_file)
            if df.empty:
                continue
            ax.plot(df["timesteps"], df["ep_rew_mean"], color=color, alpha=0.25, linewidth=1.0)
            seed_dfs.append(df[["timesteps", "ep_rew_mean"]])

        if seed_dfs:
            merged = pd.concat(seed_dfs, ignore_index=True)
            mean_df = merged.groupby("timesteps", as_index=False)["ep_rew_mean"].mean()
            label = f"{variant} ({cfg['reward_variants'].get(variant, {}).get('name', variant)})"
            ax.plot(
                mean_df["timesteps"],
                mean_df["ep_rew_mean"],
                color=color,
                linewidth=2.4,
                marker="o",
                markersize=3,
                label=label,
            )
            plotted_any = True

    ax.axhline(
        200.0, color="#555555", linestyle="--", linewidth=1.0, label="Solved threshold (200)"
    )
    ax.set_title("LunarLander-v3 PPO Training: ep_rew_mean vs Timesteps")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Mean Episode Reward (training)")
    ax.grid(True, alpha=0.3)
    if plotted_any:
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(str(out_file), dpi=150)
    plt.close(fig)

    db_path = cfg.get("paths", {}).get("db_path", "results/lab.db")
    insert_artifact(
        run_id=None,
        kind="plot",
        path=str(out_file),
        caption="Multi-seed ep_rew_mean curves",
        db_path=db_path,
    )
    return out_file


def plot_eval_comparison(
    variants: list[str],
    runs_dir: str | Path = "runs",
    out_path: str | Path = "results/eval_comparison.png",
    config_path: str | Path = "config.yaml",
) -> Path:
    """Plot wrapper-off eval mean score, landing rate, and hover rate across variants."""
    cfg = load_config(config_path)
    runs_path = Path(runs_dir)
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    labels, means, stds, landings, hovers, colors = [], [], [], [], [], []
    for variant in variants:
        evals = [
            json.loads((d / "eval.json").read_text(encoding="utf-8"))
            for d in sorted(runs_path.glob(f"{variant}_s*"))
            if (d / "eval.json").exists()
        ]
        if not evals:
            continue
        labels.append(variant)
        means.append(float(np.mean([e["mean"] for e in evals])))
        stds.append(float(np.std([e["mean"] for e in evals])))
        landings.append(float(np.mean([e["landing_rate"] for e in evals])) * 100.0)
        hovers.append(float(np.mean([e["hover_rate"] for e in evals])) * 100.0)
        colors.append(VARIANT_COLORS.get(variant, "#333333"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(labels))

    if labels:
        ax1.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.85)
        ax1.axhline(200.0, color="#555555", linestyle="--", linewidth=1.0, label="Solved (200)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.set_ylabel("Eval Mean Score (wrapper OFF)")
        ax1.set_title("Raw Environment Evaluation Score")
        ax1.grid(True, axis="y", alpha=0.3)
        ax1.legend(loc="best")

        width = 0.35
        ax2.bar(
            x - width / 2, landings, width, label="Landing Rate (%)", color="#2ca02c", alpha=0.85
        )
        ax2.bar(x + width / 2, hovers, width, label="Hover Rate (%)", color="#d62728", alpha=0.85)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("Percentage (%)")
        ax2.set_title("Landing vs Hover Rate (wrapper OFF)")
        ax2.grid(True, axis="y", alpha=0.3)
        ax2.legend(loc="best")

    fig.tight_layout()
    fig.savefig(str(out_file), dpi=150)
    plt.close(fig)

    db_path = cfg.get("paths", {}).get("db_path", "results/lab.db")
    insert_artifact(
        run_id=None,
        kind="plot",
        path=str(out_file),
        caption="Wrapper-off eval comparison (score, landing, hover)",
        db_path=db_path,
    )
    return out_file


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot ep_rew_mean learning curves across variants and seeds."
    )
    parser.add_argument(
        "--variants", nargs="+", default=["R0", "R1", "R2", "R3"], help="Variants to plot"
    )
    parser.add_argument("--out", default="results/learning_curves.png", help="Output PNG path")
    parser.add_argument(
        "--eval-out", default="results/eval_comparison.png", help="Eval comparison PNG path"
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    runs_dir = cfg.get("paths", {}).get("runs_dir", "runs")
    out = plot_learning_curves(
        args.variants, runs_dir=runs_dir, out_path=args.out, config_path=args.config
    )
    eval_out = plot_eval_comparison(
        args.variants, runs_dir=runs_dir, out_path=args.eval_out, config_path=args.config
    )
    print(f"[plots] saved learning curves -> {out} and eval comparison -> {eval_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

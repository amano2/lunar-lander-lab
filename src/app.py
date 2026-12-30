"""Optional Streamlit results viewer (F9, P2) for Lunar Lander Reward-Shaping Lab."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from src.db import rebuild_db_from_runs
from src.env import load_config


def load_tables(db_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with sqlite3.connect(str(db_path)) as conn:
        runs = pd.read_sql_query("SELECT * FROM runs", conn)
        evals = pd.read_sql_query("SELECT * FROM eval_summaries", conn)
        metrics = pd.read_sql_query("SELECT * FROM train_metrics", conn)
        artifacts = pd.read_sql_query("SELECT * FROM artifacts", conn)
    return runs, evals, metrics, artifacts


def status_badge(row: pd.Series) -> tuple[str, str]:
    if row.get("solved", 0) == 1:
        return "✅ Solved", "green"
    if float(row.get("hover_rate", 0.0)) >= 0.5:
        return "⚠️ Hacked", "red"
    return "❌ Failed", "orange"


def main() -> None:
    st.set_page_config(page_title="Lunar Lander Reward-Shaping Lab", layout="wide")
    st.title("Lunar Lander Reward-Shaping Lab")

    cfg = load_config()
    db_path = Path(cfg.get("paths", {}).get("db_path", "results/lab.db"))
    runs_dir = Path(cfg.get("paths", {}).get("runs_dir", "runs"))

    if not db_path.exists() and runs_dir.exists():
        rebuild_db_from_runs(cfg, runs_dir=runs_dir, db_path=db_path)

    if not db_path.exists():
        st.info(
            "No runs yet. Run `python -m src.train --variant R0 --seed 0 --steps 1000000` first."
        )
        return

    runs, evals, metrics, artifacts = load_tables(db_path)
    if runs.empty:
        st.info(
            "No runs yet. Run `python -m src.train --variant R0 --seed 0 --steps 1000000` first."
        )
        return

    variants_all = sorted(runs["variant_id"].unique().tolist())
    seeds_all = sorted(runs["seed"].unique().tolist())

    st.sidebar.header("Filters")
    sel_variants = st.sidebar.multiselect("Variants", variants_all, default=variants_all)
    sel_seeds = st.sidebar.multiselect("Seeds", seeds_all, default=seeds_all)
    metric_choice = st.sidebar.selectbox("Metric", ["ep_rew_mean", "eval mean", "landing rate"])

    filtered_runs = runs[runs["variant_id"].isin(sel_variants) & runs["seed"].isin(sel_seeds)]
    merged = filtered_runs.merge(evals, left_on="id", right_on="run_id", how="left")

    tab_overview, tab_curves, tab_clips, tab_lab = st.tabs(
        ["Overview", "Curves", "Clips", "Reward Lab"]
    )

    with tab_overview:
        cols = st.columns(2)
        for idx, vid in enumerate(["R0", "R1", "R2", "R3"]):
            with cols[idx % 2]:
                sub = merged[merged["variant_id"] == vid]
                vinfo = cfg["reward_variants"].get(vid, {})
                st.subheader(f"{vid}: {vinfo.get('name', vid)}")
                if sub.empty or sub["mean_score"].isna().all():
                    st.caption("No evaluated runs yet.")
                else:
                    mean_score = float(sub["mean_score"].mean())
                    landing_rate = float(sub["landing_rate"].mean()) * 100.0
                    hover_rate = float(sub["hover_rate"].mean()) * 100.0
                    badge_text, _ = status_badge(
                        pd.Series(
                            {
                                "solved": int(mean_score >= 200.0),
                                "hover_rate": hover_rate / 100.0,
                            }
                        )
                    )
                    st.markdown(f"**Status:** {badge_text}")
                    st.metric("Eval Mean Score (wrapper OFF)", f"{mean_score:.1f}")
                    st.write(
                        f"Landing Rate: **{landing_rate:.1f}%** | Hover Rate: **{hover_rate:.1f}%**"
                    )

    with tab_curves:
        if metric_choice == "ep_rew_mean":
            sub_m = metrics[metrics["run_id"].isin(filtered_runs["id"])]
            if sub_m.empty:
                st.info("No training metrics logged yet.")
            else:
                piv = sub_m.pivot_table(index="timesteps", columns="run_id", values="ep_rew_mean")
                st.line_chart(piv)
        else:
            col_name = "mean_score" if metric_choice == "eval mean" else "landing_rate"
            st.bar_chart(merged.set_index("id")[col_name])

    with tab_clips:
        clips = artifacts[artifacts["kind"] == "clip"]
        if clips.empty:
            st.info(
                "No clips recorded yet. "
                "Run `python -m src.record --run runs/R0_s0 --out clips/R0_s0.mp4`."
            )
        else:
            cols = st.columns(2)
            for idx, (_, crow) in enumerate(clips.iterrows()):
                cpath = Path(crow["path"])
                with cols[idx % 2]:
                    if cpath.exists():
                        st.video(str(cpath))
                        st.caption(f"{crow['run_id']}: {crow['caption']}")
                    else:
                        st.warning(
                            f"Missing clip file: `{cpath}`. "
                            f"Run `python -m src.record --run runs/{crow['run_id']} --out {cpath}`."
                        )

    with tab_lab:
        rows = []
        for vid, vcfg in cfg.get("reward_variants", {}).items():
            rows.append(
                {
                    "Variant": vid,
                    "Name": vcfg.get("name", vid),
                    "Formula / Rule": vcfg.get("description", ""),
                    "Parameters": str(vcfg.get("params", {})),
                    "Why it hacks / Fix": vcfg.get("why_it_hacks", ""),
                }
            )
        st.table(pd.DataFrame(rows))


if __name__ == "__main__":
    main()

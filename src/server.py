"""FastAPI + WebSocket simulation server for the Mission Control Rocket Game UI."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from stable_baselines3 import PPO

from src.db import (
    get_leaderboard,
    insert_leaderboard_entry,
    rebuild_db_from_runs,
    sync_variants_from_config,
)
from src.env import extract_terrain_profile, load_config, make_env
from src.eval import bootstrap_ci
from src.export import export_run_onnx
from src.train import train_single

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Lunar Lander Mission Control", version="2.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_MODEL_CACHE: dict[str, tuple[str, Any]] = {}
_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


class LeaderboardEntryIn(BaseModel):
    pilot_name: str = Field(default="COMMANDER", min_length=1, max_length=32)
    mode: str = Field(default="manual")
    variant_id: str | None = None
    mission: str = Field(default="calm_moon")
    seed: int = 0
    score: float
    steps: int
    outcome: str = Field(pattern="^(landed|crashed|timeout)$")


class TrainRequestIn(BaseModel):
    variant: str = Field(default="CUSTOM")
    seed: int = Field(default=0, ge=0, le=9999)
    steps: int = Field(default=50_000, ge=2_048, le=2_000_000)
    mission: str = Field(default="calm_moon")
    custom_params: dict[str, float] = Field(default_factory=dict)


def _db_path(cfg: dict[str, Any]) -> Path:
    return Path(cfg.get("paths", {}).get("db_path", "results/lab.db"))


def _runs_dir(cfg: dict[str, Any]) -> Path:
    return Path(cfg.get("paths", {}).get("runs_dir", "runs"))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _load_policy_runner(run_id: str, cfg: dict[str, Any]) -> tuple[str, Any]:
    if run_id in _MODEL_CACHE:
        return _MODEL_CACHE[run_id]

    run_dir = _runs_dir(cfg) / run_id
    onnx_path = run_dir / "policy.onnx"
    zip_path = run_dir / "model.zip"

    if onnx_path.exists():
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        _MODEL_CACHE[run_id] = ("onnx", sess)
        return _MODEL_CACHE[run_id]

    if zip_path.exists():
        model = PPO.load(str(zip_path), device="cpu")
        model.policy.set_training_mode(False)
        _MODEL_CACHE[run_id] = ("sb3", model)
        return _MODEL_CACHE[run_id]

    raise FileNotFoundError(f"No model.zip or policy.onnx found for run '{run_id}'.")


def _predict_with_diagnostics(
    runner: tuple[str, Any], obs: np.ndarray
) -> tuple[int, list[float], float]:
    kind, obj = runner
    obs_arr = np.asarray(obs, dtype=np.float32).reshape(1, -1)

    if kind == "onnx":
        logits, value = obj.run(None, {"obs": obs_arr})
        probs = _softmax(logits[0]).tolist()
        action = int(np.argmax(logits[0]))
        return action, [round(float(p), 4) for p in probs], round(float(value[0][0]), 3)

    with torch.no_grad():
        obs_t = torch.from_numpy(obs_arr)
        dist = obj.policy.get_distribution(obs_t)
        probs_t = dist.distribution.probs[0]
        val_t = obj.policy.predict_values(obs_t)[0][0]
        action = int(torch.argmax(probs_t).item())
        probs = [round(float(p), 4) for p in probs_t.numpy().tolist()]
        return action, probs, round(float(val_t.item()), 3)


def _snapshot_state(
    env: Any,
    obs: np.ndarray,
    action: int,
    raw_reward: float,
    shaped_bonus: float,
    total_raw: float,
    total_shaped: float,
    step_count: int,
    terminated: bool,
    truncated: bool,
    probs: list[float] | None = None,
    value: float | None = None,
) -> dict[str, Any]:
    u = env.unwrapped
    lander = getattr(u, "lander", None)
    pos = lander.position if lander is not None else (10.0, 10.0)
    lander_angle = float(lander.angle) if lander is not None else float(obs[4])

    if truncated or step_count >= 1000:
        outcome = "timeout"
    elif terminated and raw_reward >= 50.0:
        outcome = "landed"
    elif terminated:
        outcome = "crashed"
    else:
        outcome = "flying"

    return {
        "world_x": round(float(pos[0]), 4),
        "world_y": round(float(pos[1]), 4),
        "angle": round(lander_angle, 4),
        "obs": [round(float(v), 4) for v in obs],
        "action": int(action),
        "raw_reward": round(float(raw_reward), 3),
        "shaped_bonus": round(float(shaped_bonus), 3),
        "total_raw": round(float(total_raw), 2),
        "total_shaped": round(float(total_shaped), 2),
        "step": int(step_count),
        "done": bool(terminated or truncated),
        "outcome": outcome,
        "probs": probs,
        "value": value,
    }


@app.get("/")
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Mission Control UI not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    cfg = load_config()
    return {
        "env_id": cfg.get("env_id", "LunarLander-v3"),
        "reward_variants": cfg.get("reward_variants", {}),
        "mission_profiles": cfg.get("mission_profiles", {}),
        "server": cfg.get("server", {"fps": 50}),
    }


@app.get("/api/runs")
def list_runs() -> dict[str, Any]:
    cfg = load_config()
    db_path = _db_path(cfg)
    runs_dir = _runs_dir(cfg)
    if not db_path.exists() and runs_dir.exists():
        rebuild_db_from_runs(cfg, runs_dir=runs_dir, db_path=db_path)

    sync_variants_from_config(cfg, db_path=db_path)
    with sqlite3.connect(str(db_path), timeout=15.0) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT r.id, r.variant_id, r.seed, r.total_timesteps, r.status,
                   e.episodes, e.mean_score, e.std_score, e.landing_rate,
                   e.hover_rate, e.mean_ep_len, e.solved
            FROM runs r
            LEFT JOIN eval_summaries e ON r.id = e.run_id
            ORDER BY r.variant_id, r.seed
            """
        ).fetchall()

    runs_list: list[dict[str, Any]] = []
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        item = dict(row)
        rdir = runs_dir / item["id"]
        item["has_model"] = (rdir / "model.zip").exists()
        item["has_onnx"] = (rdir / "policy.onnx").exists()
        runs_list.append(item)
        if item["mean_score"] is not None:
            by_variant.setdefault(item["variant_id"], []).append(item)

    variant_stats: dict[str, Any] = {}
    for vid, items in by_variant.items():
        scores = [float(i["mean_score"]) for i in items]
        landings = [float(i["landing_rate"]) * 100.0 for i in items]
        hovers = [float(i["hover_rate"]) * 100.0 for i in items]
        variant_stats[vid] = {
            "count": len(items),
            "score_ci": bootstrap_ci(scores),
            "landing_ci": bootstrap_ci(landings),
            "hover_ci": bootstrap_ci(hovers),
        }

    return {"runs": runs_list, "variant_stats": variant_stats}


@app.get("/api/runs/{run_id}/metrics")
def get_run_metrics(run_id: str) -> dict[str, Any]:
    cfg = load_config()
    db_path = _db_path(cfg)
    if not db_path.exists():
        return {"run_id": run_id, "points": []}
    with sqlite3.connect(str(db_path), timeout=15.0) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT timesteps, ep_rew_mean, ep_len_mean
            FROM train_metrics WHERE run_id = ? ORDER BY timesteps
            """,
            (run_id,),
        ).fetchall()
    return {"run_id": run_id, "points": [dict(r) for r in rows]}


@app.get("/api/leaderboard")
def read_leaderboard(limit: int = 25, mission: str | None = None) -> dict[str, Any]:
    cfg = load_config()
    entries = get_leaderboard(limit=limit, mission=mission, db_path=_db_path(cfg))
    return {"entries": entries}


@app.post("/api/leaderboard")
def create_leaderboard_entry(entry: LeaderboardEntryIn) -> dict[str, Any]:
    cfg = load_config()
    row_id = insert_leaderboard_entry(
        pilot_name=entry.pilot_name,
        mode=entry.mode,
        variant_id=entry.variant_id,
        mission=entry.mission,
        seed=entry.seed,
        score=entry.score,
        steps=entry.steps,
        outcome=entry.outcome,
        db_path=_db_path(cfg),
    )
    return {"id": row_id, "status": "saved"}


@app.post("/api/export/{run_id}")
def trigger_onnx_export(run_id: str) -> dict[str, Any]:
    cfg = load_config()
    run_dir = _runs_dir(cfg) / run_id
    if not (run_dir / "model.zip").exists():
        raise HTTPException(status_code=404, detail=f"Model not found for {run_id}")
    out_path = export_run_onnx(run_dir)
    _MODEL_CACHE.pop(run_id, None)
    return {"run_id": run_id, "onnx_path": str(out_path)}


@app.post("/api/train")
def start_training_job(req: TrainRequestIn) -> dict[str, Any]:
    job_id = str(uuid.uuid4())[:8]
    run_id = (
        f"CUSTOM_{job_id}_s{req.seed}"
        if req.variant == "CUSTOM"
        else f"{req.variant}_s{req.seed}"
    )
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "run_id": run_id,
            "variant": req.variant,
            "seed": req.seed,
            "steps": req.steps,
            "mission": req.mission,
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "error": None,
        }

    def _worker() -> None:
        try:
            train_single(
                variant=req.variant,
                seed=req.seed,
                steps=req.steps,
                eval_episodes=10,
                mission=req.mission,
                custom_params=req.custom_params if req.variant == "CUSTOM" else None,
                run_id_override=run_id,
            )
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "done"
                _JOBS[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "failed"
                _JOBS[job_id]["error"] = str(exc)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    return {"job_id": job_id, "run_id": run_id, "status": "running"}


@app.get("/api/jobs")
def list_jobs() -> dict[str, Any]:
    with _JOBS_LOCK:
        return {"jobs": list(_JOBS.values())}


@app.websocket("/ws/play")
async def play_websocket(websocket: WebSocket) -> None:
    await websocket.accept()
    cfg = load_config()
    base_fps = int(cfg.get("server", {}).get("fps", 50))

    env_left: Any = None
    env_right: Any = None
    mode = "manual"
    run_id = "R3_s1"
    variant = "R3"
    mission = "calm_moon"
    seed = 0
    speed = 1.0
    paused = True
    manual_action = 0

    obs_l = np.zeros(8, dtype=np.float32)
    obs_r = np.zeros(8, dtype=np.float32)
    state_l: dict[str, Any] = {}
    state_r: dict[str, Any] = {}
    runner: tuple[str, Any] | None = None

    def _close_envs() -> None:
        nonlocal env_left, env_right
        if env_left is not None:
            env_left.close()
            env_left = None
        if env_right is not None:
            env_right.close()
            env_right = None

    async def _init_session(msg: dict[str, Any]) -> None:
        nonlocal env_left, env_right, mode, run_id, variant, mission, seed, speed, paused
        nonlocal obs_l, obs_r, state_l, state_r, runner, manual_action

        _close_envs()
        mode = str(msg.get("mode", "manual"))
        run_id = str(msg.get("run_id", "R3_s1"))
        variant = str(msg.get("variant", "R3"))
        mission = str(msg.get("mission", "calm_moon"))
        seed = int(msg.get("seed", 0))
        speed = max(0.5, min(3.0, float(msg.get("speed", 1.0))))
        custom_params = msg.get("custom_reward")
        paused = bool(msg.get("paused", False))
        manual_action = 0

        runner = None
        if mode in ("ai", "race"):
            runner = _load_policy_runner(run_id, cfg)

        wrap_variant = variant if variant in ("R0", "R1", "R2", "R3", "CUSTOM") else "R0"
        env_left = make_env(
            variant=wrap_variant,
            seed=seed,
            config=cfg,
            mission=mission,
            custom_params=custom_params if wrap_variant == "CUSTOM" else None,
        )
        obs_l, _ = env_left.reset(seed=seed)
        terrain = extract_terrain_profile(env_left)

        probs_init: list[float] | None = None
        val_init: float | None = None
        if mode == "ai" and runner is not None:
            _, probs_init, val_init = _predict_with_diagnostics(runner, obs_l)

        state_l = _snapshot_state(
            env_left, obs_l, 0, 0.0, 0.0, 0.0, 0.0, 0, False, False, probs_init, val_init
        )

        if mode == "race":
            env_right = make_env(
                variant=wrap_variant,
                seed=seed,
                config=cfg,
                mission=mission,
                custom_params=custom_params if wrap_variant == "CUSTOM" else None,
            )
            obs_r, _ = env_right.reset(seed=seed)
            _, probs_r, val_r = _predict_with_diagnostics(runner, obs_r)  # type: ignore[arg-type]
            state_r = _snapshot_state(
                env_right, obs_r, 0, 0.0, 0.0, 0.0, 0.0, 0, False, False, probs_r, val_r
            )
        else:
            state_r = {}

        await websocket.send_json(
            {
                "type": "init",
                "mode": mode,
                "run_id": run_id,
                "variant": wrap_variant,
                "mission": mission,
                "seed": seed,
                "terrain": terrain,
                "left": state_l,
                "right": state_r if mode == "race" else None,
            }
        )

    recv_task: asyncio.Task[str] | None = asyncio.create_task(websocket.receive_text())
    try:
        while True:
            # Consume completed control messages without cancelling receive_text()
            while recv_task is not None and recv_task.done():
                raw_msg = recv_task.result()
                recv_task = asyncio.create_task(websocket.receive_text())
                msg = json.loads(raw_msg)
                cmd = msg.get("cmd")
                if cmd == "start":
                    try:
                        await _init_session(msg)
                    except Exception as exc:
                        await websocket.send_json({"type": "error", "message": str(exc)})
                elif cmd == "action":
                    manual_action = int(msg.get("action", 0))
                elif cmd == "pause":
                    paused = True
                elif cmd == "resume":
                    paused = False
                elif cmd == "speed":
                    speed = max(0.5, min(3.0, float(msg.get("speed", 1.0))))

            if env_left is not None and not paused:
                left_done = bool(state_l.get("done", False))
                right_done = bool(state_r.get("done", True)) if mode == "race" else True

                if not left_done:
                    if mode == "ai" and runner is not None:
                        act_l, probs_l, val_l = _predict_with_diagnostics(runner, obs_l)
                    else:
                        act_l, probs_l, val_l = manual_action, None, None
                    obs_l, _, term_l, trunc_l, info_l = env_left.step(act_l)
                    raw_l = float(info_l.get("raw_reward", 0.0))
                    shp_l = float(info_l.get("shaped_bonus", 0.0))
                    state_l = _snapshot_state(
                        env_left,
                        obs_l,
                        act_l,
                        raw_l,
                        shp_l,
                        float(state_l["total_raw"]) + raw_l,
                        float(state_l["total_shaped"]) + shp_l,
                        int(state_l["step"]) + 1,
                        bool(term_l),
                        bool(trunc_l),
                        probs_l,
                        val_l,
                    )

                if (
                    mode == "race"
                    and env_right is not None
                    and runner is not None
                    and not right_done
                ):
                    act_r, probs_r, val_r = _predict_with_diagnostics(runner, obs_r)
                    obs_r, _, term_r, trunc_r, info_r = env_right.step(act_r)
                    raw_r = float(info_r.get("raw_reward", 0.0))
                    shp_r = float(info_r.get("shaped_bonus", 0.0))
                    state_r = _snapshot_state(
                        env_right,
                        obs_r,
                        act_r,
                        raw_r,
                        shp_r,
                        float(state_r["total_raw"]) + raw_r,
                        float(state_r["total_shaped"]) + shp_r,
                        int(state_r["step"]) + 1,
                        bool(term_r),
                        bool(trunc_r),
                        probs_r,
                        val_r,
                    )

                await websocket.send_json(
                    {
                        "type": "tick",
                        "left": state_l,
                        "right": state_r if mode == "race" else None,
                    }
                )

                if state_l.get("done") and (mode != "race" or state_r.get("done")):
                    paused = True

            await asyncio.sleep(1.0 / (base_fps * speed))
    except WebSocketDisconnect:
        pass
    finally:
        if recv_task is not None and not recv_task.done():
            recv_task.cancel()
        _close_envs()

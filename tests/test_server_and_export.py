"""Tests for mission profiles, CUSTOM wrapper, ONNX export, and FastAPI/WebSocket server."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from stable_baselines3 import PPO

from src.env import extract_terrain_profile, load_config, make_env
from src.eval import bootstrap_ci
from src.export import export_run_onnx
from src.server import app


def test_mission_profiles_and_custom_wrapper() -> None:
    cfg = load_config("config.yaml")
    env = make_env(
        variant="CUSTOM",
        seed=0,
        config=cfg,
        mission="gusty_ridge",
        custom_params={"time_fee": -0.02, "bonus": 0.5, "upright_angle": 0.2, "slow_speed": 0.2},
    )
    try:
        terrain = extract_terrain_profile(env)
        assert len(terrain["terrain"]) > 2
        assert terrain["helipad_x1"] < terrain["helipad_x2"]
        _, _, _, _, info = env.step(0)
        assert "raw_reward" in info
        assert "shaped_bonus" in info
    finally:
        env.close()


def test_bootstrap_ci() -> None:
    stats = bootstrap_ci([200.0, 210.0, 220.0])
    assert stats["mean"] == pytest.approx(210.0)
    assert stats["ci_low"] <= stats["mean"] <= stats["ci_high"]
    assert stats["iqr"] == pytest.approx(10.0)


def test_onnx_export_parity(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    env = make_env(variant=None, seed=0)
    try:
        model = PPO("MlpPolicy", env, n_steps=64, batch_size=32, verbose=0, device="cpu")
        run_dir = tmp_path / "R0_s0"
        run_dir.mkdir()
        model.save(str(run_dir / "model"))
    finally:
        env.close()

    onnx_path = export_run_onnx(run_dir, verify=True)
    assert onnx_path.exists()


def test_fastapi_rest_and_websocket() -> None:
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json() == {"status": "ok"}

    cfg_data = client.get("/api/config").json()
    assert "calm_moon" in cfg_data["mission_profiles"]
    assert "R3" in cfg_data["reward_variants"]

    runs_data = client.get("/api/runs").json()
    assert "runs" in runs_data
    assert "variant_stats" in runs_data

    # Test manual WebSocket game launch & stepping
    with client.websocket_connect("/ws/play") as ws:
        ws.send_json(
            {
                "cmd": "start",
                "mode": "manual",
                "variant": "R0",
                "mission": "calm_moon",
                "seed": 0,
                "paused": False,
                "speed": 3.0,
            }
        )
        init_pkt = ws.receive_json()
        assert init_pkt["type"] == "init"
        assert np.isfinite(init_pkt["left"]["world_x"])
        assert len(init_pkt["terrain"]["terrain"]) > 2

        ws.send_json({"cmd": "action", "action": 2})
        tick_pkt = ws.receive_json()
        assert tick_pkt["type"] == "tick"
        assert tick_pkt["left"]["step"] >= 1

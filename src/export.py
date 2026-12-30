"""Export trained SB3 PPO policies to ONNX and verify parity with onnxruntime."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from stable_baselines3 import PPO

from src.env import load_config


class _ActorCriticExport(torch.nn.Module):
    """Lightweight actor-critic forward wrapper outputting (action_logits, value)."""

    def __init__(self, policy: Any) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.policy.extract_features(obs)
        if self.policy.share_features_extractor:
            latent_pi, latent_vf = self.policy.mlp_extractor(features)
        else:
            pi_feat, vf_feat = features
            latent_pi = self.policy.mlp_extractor.forward_actor(pi_feat)
            latent_vf = self.policy.mlp_extractor.forward_critic(vf_feat)
        logits = self.policy.action_net(latent_pi)
        value = self.policy.value_net(latent_vf)
        return logits, value


def export_run_onnx(run_dir: str | Path, verify: bool = True) -> Path:
    """Export runs/<run_id>/model.zip to runs/<run_id>/policy.onnx and verify parity."""
    run_path = Path(run_dir)
    model_path = run_path / "model.zip"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = PPO.load(str(model_path), device="cpu")
    model.policy.set_training_mode(False)
    wrapper = _ActorCriticExport(model.policy)
    wrapper.eval()

    obs_dim = int(model.observation_space.shape[0])  # type: ignore[index]
    dummy = torch.zeros((1, obs_dim), dtype=torch.float32)
    out_path = run_path / "policy.onnx"

    torch.onnx.export(
        wrapper,
        (dummy,),
        str(out_path),
        input_names=["obs"],
        output_names=["logits", "value"],
        dynamic_axes={"obs": {0: "batch"}, "logits": {0: "batch"}, "value": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    if verify:
        rng = np.random.default_rng(0)
        sample = rng.normal(size=(4, obs_dim)).astype(np.float32)
        with torch.no_grad():
            pt_logits, pt_val = wrapper(torch.from_numpy(sample))
        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_logits, ort_val = sess.run(None, {"obs": sample})
        if not np.allclose(pt_logits.numpy(), ort_logits, atol=1e-4):
            raise AssertionError("ONNX logits mismatch against PyTorch policy.")
        if not np.allclose(pt_val.numpy(), ort_val, atol=1e-4):
            raise AssertionError("ONNX value mismatch against PyTorch policy.")

    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Export SB3 PPO models to ONNX.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", help="Path to a single run directory, e.g. runs/R3_s1")
    group.add_argument("--all", action="store_true", help="Export all runs in runs_dir")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    if args.run:
        out = export_run_onnx(args.run)
        print(f"[export] exported & verified -> {out}")
        return 0

    cfg = load_config(args.config)
    runs_dir = Path(cfg.get("paths", {}).get("runs_dir", "runs"))
    count = 0
    for run_dir in sorted(runs_dir.iterdir()):
        if run_dir.is_dir() and (run_dir / "model.zip").exists():
            out = export_run_onnx(run_dir)
            print(f"[export] {run_dir.name} -> {out}")
            count += 1
    print(f"[export] completed {count} model(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

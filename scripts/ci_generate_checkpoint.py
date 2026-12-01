"""
CI helper: trains a minimal BC policy and saves a checkpoint.
Used by the benchmark job in CI so it has a .pt file to benchmark
without needing MLflow or a full training run.

Usage:
    python scripts/ci_generate_checkpoint.py
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import BCPolicy

DATA_PATH = "data/demos.npz"
OUT_PATH = "checkpoints/bc_policy.pt"
EPOCHS = 20


def main():
    if not os.path.exists(DATA_PATH):
        print(f"[ci_checkpoint] ERROR: {DATA_PATH} not found. Run generate_demos.py first.")
        sys.exit(1)

    d = np.load(DATA_PATH)
    obs = torch.tensor(d["obs"], dtype=torch.float32)
    act = torch.tensor(d["actions"], dtype=torch.float32)

    obs_mean = obs.mean(0)
    obs_std = obs.std(0).clamp(min=1e-8)
    obs_n = (obs - obs_mean) / obs_std

    model = BCPolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(EPOCHS):
        loss = ((model(obs_n) - act) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "policy_type": "bc",
        },
        OUT_PATH,
    )
    print(f"[ci_checkpoint] Saved to {OUT_PATH}  (loss={loss.item():.6f})")


if __name__ == "__main__":
    main()

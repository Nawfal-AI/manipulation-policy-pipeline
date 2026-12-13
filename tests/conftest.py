"""Shared fixtures: an isolated MLflow registry (SQLite + local artifacts) per test session."""
import importlib.util
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models import BCPolicy  # noqa: E402

MODEL = "test-policy"


def make_demos(path, n=1200, seed=0):
    """Synthetic demonstrations with the real schema (obs, actions, episode_ids)."""
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(n, 8)).astype(np.float32)
    actions = (0.05 * np.tanh(obs[:, :2])).astype(np.float32)
    np.savez(path, obs=obs, actions=actions, episode_ids=np.repeat(np.arange(n // 6), 6)[:n])
    return path


def load_script(name, relpath):
    """Import a script from the (non-package) mlflow/ directory by path."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def mlflow_env(tmp_path_factory):
    import mlflow

    root = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{root}/mlflow.db"
    os.environ["MLFLOW_TRACKING_URI"] = uri
    mlflow.set_tracking_uri(uri)
    exp_id = mlflow.create_experiment("tests", artifact_location=str(root / "artifacts"))
    mlflow.set_experiment(experiment_id=exp_id)
    return uri


def register_version(client, name, *, loss, policy_type="bc", seed=0, stage="Staging"):
    """Log a run with a real checkpoint artifact and register it; returns the model version."""
    import mlflow

    torch.manual_seed(seed)
    model = BCPolicy()
    with mlflow.start_run() as run:
        mlflow.log_params({"policy_type": policy_type})
        mlflow.log_metric("final_loss", loss)
        os.makedirs("/tmp/ckpt_test", exist_ok=True)
        path = f"/tmp/ckpt_test/{run.info.run_id}.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "policy_type": policy_type,
                "obs_mean": torch.zeros(1, 8),
                "obs_std": torch.ones(1, 8),
            },
            path,
        )
        mlflow.log_artifact(path, artifact_path="checkpoints")
    try:
        client.create_registered_model(name)
    except Exception:
        pass
    mv = client.create_model_version(name, f"runs:/{run.info.run_id}/checkpoints", run.info.run_id)
    client.transition_model_version_stage(name, mv.version, stage=stage)
    return mv

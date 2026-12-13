"""Promotion-gate behaviour against a real (SQLite) MLflow registry."""
import json

import numpy as np
import pytest
from mlflow import MlflowClient

from mlplatform.registry import promotion_gate as gate
from tests.conftest import load_script, make_demos, register_version


@pytest.fixture()
def client(mlflow_env):
    return MlflowClient()


@pytest.fixture()
def demos(tmp_path):
    return make_demos(str(tmp_path / "demos.npz"))


def run_gate(tmp_path, name, demos, *extra):
    out = tmp_path / "gate.json"
    code = gate.main(["--model-name", name, "--data", demos, "--skip-success", "--output", str(out), *extra])
    return code, json.loads(out.read_text())


def test_good_model_is_promoted_and_tagged(client, tmp_path, demos):
    name = "gate-good"
    mv = register_version(client, name, loss=1e-4)
    code, summary = run_gate(tmp_path, name, demos)
    assert code == 0 and summary["promoted"] is True
    assert client.get_model_version(name, mv.version).current_stage == "Production"
    tags = client.get_model_version(name, mv.version).tags
    assert tags["gate.accuracy"] == "pass" and tags["gate.promoted"] == "true"


def test_high_loss_model_is_blocked_and_production_unchanged(client, tmp_path, demos):
    name = "gate-bad-loss"
    good = register_version(client, name, loss=1e-4)
    assert run_gate(tmp_path, name, demos)[0] == 0  # v1 -> Production
    bad = register_version(client, name, loss=5e-3)  # worse than the 5e-4 BC threshold
    code, summary = run_gate(tmp_path, name, demos)
    assert code == 1 and summary["blocked_by"] == ["accuracy"]
    assert client.get_model_version(name, bad.version).current_stage == "Staging"
    assert client.get_model_version(name, good.version).current_stage == "Production"
    assert client.get_model_version(name, bad.version).tags["gate.promoted"] == "false"


def test_untrained_loss_would_pass_the_old_threshold_but_fails_now():
    """Regression: the original 1e-2 threshold let an untrained BC network (loss ~1e-3) through."""
    assert gate.DEFAULT_MAX_LOSS["bc"] < 1.1e-3 < 1e-2


def test_diffusion_uses_its_own_loss_scale(client, tmp_path, demos):
    name = "gate-diffusion"
    register_version(client, name, loss=0.04, policy_type="diffusion")
    # 0.04 would fail the BC threshold (5e-4) but is fine on the diffusion scale
    mv = client.search_model_versions(f"name='{name}'")[0]
    assert gate.gate_accuracy(client, mv, None).status == gate.PASS


def test_latency_budget_blocks(client, tmp_path, demos):
    name = "gate-latency"
    register_version(client, name, loss=1e-4)
    code, summary = run_gate(tmp_path, name, demos, "--max-latency-ms", "0.0000001", "--dry-run")
    assert code == 1 and "latency" in summary["blocked_by"]


def test_no_staging_version_fails(client, tmp_path, demos):
    code, summary = run_gate(tmp_path, "does-not-exist", demos)
    assert code == 1 and summary["error"] == "no staging version"


def test_drift_detects_a_shifted_distribution(tmp_path):
    ref = make_demos(str(tmp_path / "ref.npz"), seed=1)
    shifted = np.load(ref)
    cur = str(tmp_path / "cur.npz")
    np.savez(cur, obs=shifted["obs"] + 3.0, actions=shifted["actions"])
    same = gate.gate_drift(ref, ref, None, 0.5, require_data=True)
    moved = gate.gate_drift(ref, cur, None, 0.5, require_data=True)
    assert same.status == gate.PASS and same.value == 0.0
    assert moved.status == gate.FAIL and moved.value > 0.5


def test_missing_drift_data_is_skipped_unless_required(tmp_path):
    assert gate.gate_drift(None, None, str(tmp_path / "nope.npz"), 0.5, require_data=False).status == gate.SKIP
    assert gate.gate_drift(None, None, str(tmp_path / "nope.npz"), 0.5, require_data=True).status == gate.FAIL


def test_rollback_restores_previous_production(client, tmp_path, demos):
    name = "gate-rollback"
    v1 = register_version(client, name, loss=1e-4)
    assert run_gate(tmp_path, name, demos)[0] == 0
    v2 = register_version(client, name, loss=2e-4)
    assert run_gate(tmp_path, name, demos)[0] == 0  # v2 now Production, v1 Archived
    registry = load_script("model_registry", "mlflow/model_registry.py")
    registry.rollback(client, name)
    assert client.get_model_version(name, v1.version).current_stage == "Production"
    assert client.get_model_version(name, v2.version).current_stage == "Archived"

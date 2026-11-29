"""
Automated Model Promotion Gate
================================
Evaluates a Staging model against three quality gates before promoting
it to Production. If any gate fails the promotion is blocked and the
CI step exits non-zero, preventing deployment.

Gates:
  1. Accuracy gate   — final_loss must be below a configured threshold
  2. Latency gate    — p95 inference latency must be below budget (ms)
  3. Drift gate      — no data drift detected on validation observations

Usage (CI):
    python platform/registry/promotion_gate.py \\
        --model-name manipulation-policy-prod \\
        --max-loss 0.01 \\
        --max-latency-ms 5.0 \\
        --data data/demos.npz

Usage (manual):
    python platform/registry/promotion_gate.py --model-name manipulation-policy-prod
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from models import BCPolicy, DiffusionPolicy

import mlflow
from mlflow import MlflowClient

# ── Default gate thresholds ────────────────────────────────────────────────────
DEFAULT_MAX_LOSS = 0.01
DEFAULT_MAX_LATENCY_MS = 10.0
DEFAULT_DRIFT_THRESHOLD = 0.5
LATENCY_WARMUP = 20
LATENCY_RUNS = 100


def _load_model_from_registry(client: MlflowClient, model_name: str):
    """Return (model, run_id, version, policy_type) for the latest Staging version."""
    versions = client.search_model_versions(f"name='{model_name}'")
    staging = [v for v in versions if v.current_stage == "Staging"]
    if not staging:
        print(f"[gate] FAIL — no Staging version found for '{model_name}'")
        sys.exit(1)
    latest = max(staging, key=lambda v: int(v.version))
    print(f"[gate] Evaluating version {latest.version} (run_id={latest.run_id})")
    return latest


def gate_accuracy(client: MlflowClient, model_version, max_loss: float) -> bool:
    """Gate 1: logged final_loss must be <= max_loss."""
    run = client.get_run(model_version.run_id)
    loss = run.data.metrics.get("final_loss", float("inf"))
    passed = loss <= max_loss
    status = "PASS" if passed else "FAIL"
    print(f"[gate][accuracy] final_loss={loss:.5f}  threshold={max_loss}  {status}")
    return passed


def gate_latency(client: MlflowClient, model_version, max_latency_ms: float) -> bool:
    """Gate 2: measure p95 CPU inference latency on a batch-1 input."""
    run = client.get_run(model_version.run_id)
    policy_type = run.data.params.get("policy_type", "bc")
    model = BCPolicy() if policy_type == "bc" else DiffusionPolicy()

    # Download checkpoint artifact
    artifact_dir = client.download_artifacts(model_version.run_id, "checkpoints")
    ckpt_files = [f for f in os.listdir(artifact_dir) if f.endswith(".pt")]
    if not ckpt_files:
        print("[gate][latency] FAIL — no .pt checkpoint artifact found")
        return False

    ckpt_path = os.path.join(artifact_dir, ckpt_files[0])
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    obs = torch.randn(1, 8)
    # Warmup
    with torch.no_grad():
        for _ in range(LATENCY_WARMUP):
            model(obs)
    # Timed
    latencies = []
    with torch.no_grad():
        for _ in range(LATENCY_RUNS):
            t0 = time.perf_counter()
            model(obs)
            latencies.append((time.perf_counter() - t0) * 1000)

    p95 = float(np.percentile(latencies, 95))
    passed = p95 <= max_latency_ms
    status = "PASS" if passed else "FAIL"
    print(f"[gate][latency] p95={p95:.3f}ms  threshold={max_latency_ms}ms  {status}")
    return passed


def gate_drift(data_path: str, threshold: float) -> bool:
    """Gate 3: run Evidently drift check on validation observations."""
    if not os.path.exists(data_path):
        print(f"[gate][drift] SKIP — data not found at {data_path}")
        return True  # non-blocking when data is unavailable in CI

    try:
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset
        import pandas as pd

        feature_names = ["ee_x", "ee_y", "obj_x", "obj_y", "goal_x", "goal_y", "delta_x", "delta_y"]
        d = np.load(data_path)
        obs = d["obs"]
        n = len(obs)
        ref_df = pd.DataFrame(obs[: n // 2], columns=feature_names)
        cur_df = pd.DataFrame(obs[n // 2 :], columns=feature_names)

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_df, current_data=cur_df)
        result = report.as_dict()["metrics"][0]["result"]
        share = result.get("share_of_drifted_columns", 0.0)
        passed = share < threshold
        status = "PASS" if passed else "FAIL"
        print(f"[gate][drift] share_drifted={share:.1%}  threshold={threshold:.1%}  {status}")
        return passed
    except ImportError:
        print("[gate][drift] SKIP — evidently not installed")
        return True


def promote(client: MlflowClient, model_name: str, model_version) -> None:
    client.transition_model_version_stage(
        name=model_name,
        version=model_version.version,
        stage="Production",
        archive_existing_versions=True,
    )
    print(f"\n[gate] PROMOTED version {model_version.version} to Production")


def main():
    parser = argparse.ArgumentParser(description="Automated model promotion gate")
    parser.add_argument("--model-name", default="manipulation-policy-prod")
    parser.add_argument("--max-loss", type=float, default=DEFAULT_MAX_LOSS)
    parser.add_argument("--max-latency-ms", type=float, default=DEFAULT_MAX_LATENCY_MS)
    parser.add_argument("--drift-threshold", type=float, default=DEFAULT_DRIFT_THRESHOLD)
    parser.add_argument("--data", default="data/demos.npz")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate gates but do not promote")
    args = parser.parse_args()

    client = MlflowClient()
    model_version = _load_model_from_registry(client, args.model_name)

    print(f"\n── Running promotion gates ──────────────────────────────────")
    results = {
        "accuracy": gate_accuracy(client, model_version, args.max_loss),
        "latency": gate_latency(client, model_version, args.max_latency_ms),
        "drift": gate_drift(args.data, args.drift_threshold),
    }
    print(f"────────────────────────────────────────────────────────────")

    all_passed = all(results.values())
    summary = {
        "model_name": args.model_name,
        "version": model_version.version,
        "run_id": model_version.run_id,
        "gates": results,
        "promoted": False,
    }

    if all_passed:
        if args.dry_run:
            print("[gate] All gates PASSED. Dry-run mode — skipping promotion.")
        else:
            promote(client, args.model_name, model_version)
            summary["promoted"] = True
        # Write summary for CI artifact upload
        with open("platform/registry/gate_result.json", "w") as f:
            json.dump(summary, f, indent=2)
        sys.exit(0)
    else:
        failed = [k for k, v in results.items() if not v]
        print(f"\n[gate] BLOCKED — failed gates: {failed}")
        with open("platform/registry/gate_result.json", "w") as f:
            json.dump(summary, f, indent=2)
        sys.exit(1)


if __name__ == "__main__":
    main()

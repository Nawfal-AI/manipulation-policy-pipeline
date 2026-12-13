"""
Automated Model Promotion Gate
==============================
Evaluates the newest *Staging* version of a registered model against four
quality gates and promotes it to *Production* only if every gate passes.
A blocked promotion exits non-zero, so CI / CD can stop the rollout.

Gates
-----
1. accuracy - logged ``final_loss`` is below a *policy-specific* threshold
              (BC and Diffusion losses are not on the same scale).
2. success  - closed-loop task success rate in the PushEnv simulator is
              above a minimum (training loss alone does not prove the policy
              can do the task; the diffusion policy in this repo is a good
              example).
3. latency  - p95 batch-1 CPU inference latency is below budget.
4. drift    - Evidently reports a share of drifted features below a limit
              when comparing a *reference* dataset to a *current* one.

Every gate records its measured value, threshold and verdict. The verdicts are
written to ``--output`` (JSON, uploaded as a CI artifact) and attached to the
model version as MLflow tags (``gate.<name>``) so the decision is auditable
from the registry itself.

Threshold rationale (see ``docs/GATES.md``): the BC default of 5e-4 sits
between an untrained network (first-epoch loss ~1.1e-3) and a converged one
(~1.7e-4); a threshold of 1e-2 would let an untrained model through.

Usage
-----
    python mlplatform/registry/promotion_gate.py --model-name manipulation-policy-prod
    python mlplatform/registry/promotion_gate.py --dry-run          # evaluate only
    python mlplatform/registry/promotion_gate.py --tracking-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from models import BCPolicy, DiffusionPolicy  # noqa: E402

from mlflow import MlflowClient  # noqa: E402
import mlflow  # noqa: E402

# ── Defaults ──────────────────────────────────────────────────────────────────
# final_loss thresholds per policy type. BC: MSE on actions. Diffusion: MSE on
# predicted noise (different scale; first epoch ~0.6, converged ~0.04).
DEFAULT_MAX_LOSS = {"bc": 5e-4, "diffusion": 0.1}
DEFAULT_MIN_SUCCESS = 0.80
DEFAULT_SUCCESS_EPISODES = 50
DEFAULT_MAX_LATENCY_MS = 10.0
DEFAULT_DRIFT_THRESHOLD = 0.5
LATENCY_WARMUP = 20
LATENCY_RUNS = 100
FEATURE_NAMES = ["ee_x", "ee_y", "obj_x", "obj_y", "goal_x", "goal_y", "delta_x", "delta_y"]

PASS, FAIL, SKIP = "pass", "fail", "skipped"


@dataclass
class GateResult:
    name: str
    status: str  # pass | fail | skipped
    value: Optional[float]
    threshold: Optional[float]
    detail: str = ""

    @property
    def blocking(self) -> bool:
        return self.status == FAIL


# ── Registry helpers ──────────────────────────────────────────────────────────
def latest_staging(client: MlflowClient, model_name: str):
    versions = client.search_model_versions(f"name='{model_name}'")
    staging = [v for v in versions if v.current_stage == "Staging"]
    if not staging:
        return None
    return max(staging, key=lambda v: int(v.version))


def download_checkpoint(client: MlflowClient, run_id: str) -> Optional[str]:
    artifact_dir = client.download_artifacts(run_id, "checkpoints")
    files = sorted(f for f in os.listdir(artifact_dir) if f.endswith(".pt"))
    return os.path.join(artifact_dir, files[0]) if files else None


def _load_ckpt(path: str) -> dict:
    return torch.load(path, map_location="cpu")


def _build(policy_type: str):
    return BCPolicy() if policy_type == "bc" else DiffusionPolicy()


# ── Gates ─────────────────────────────────────────────────────────────────────
def gate_accuracy(client: MlflowClient, mv, max_loss: Optional[float]) -> GateResult:
    run = client.get_run(mv.run_id)
    policy_type = run.data.params.get("policy_type", "bc")
    threshold = max_loss if max_loss is not None else DEFAULT_MAX_LOSS.get(policy_type, DEFAULT_MAX_LOSS["bc"])
    loss = run.data.metrics.get("final_loss")
    if loss is None:
        return GateResult("accuracy", FAIL, None, threshold, "run has no final_loss metric")
    ok = loss <= threshold
    return GateResult("accuracy", PASS if ok else FAIL, float(loss), threshold, f"policy_type={policy_type}")


def gate_success(ckpt_path: Optional[str], min_success: float, episodes: int) -> GateResult:
    """Closed-loop rollouts in the simulator with seeds disjoint from demo generation."""
    if ckpt_path is None:
        return GateResult("success", FAIL, None, min_success, "no checkpoint artifact")
    from envs.push_env import PushEnv, PushEnvConfig
    from evaluate_policy import rollout

    ckpt = _load_ckpt(ckpt_path)
    model = _build(ckpt.get("policy_type", "bc"))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    env = PushEnv(PushEnvConfig())
    wins = 0
    for ep in range(episodes):
        env.seed(10_000 + ep)
        ok, _ = rollout(env, model, ckpt["obs_mean"], ckpt["obs_std"], "cpu")
        wins += int(ok)
    rate = wins / episodes
    return GateResult("success", PASS if rate >= min_success else FAIL, rate, min_success, f"{episodes} episodes")


def gate_latency(ckpt_path: Optional[str], max_latency_ms: float) -> GateResult:
    if ckpt_path is None:
        return GateResult("latency", FAIL, None, max_latency_ms, "no checkpoint artifact")
    ckpt = _load_ckpt(ckpt_path)
    model = _build(ckpt.get("policy_type", "bc"))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    obs = torch.randn(1, 8)
    with torch.no_grad():
        for _ in range(LATENCY_WARMUP):
            model.act(obs)
        samples = []
        for _ in range(LATENCY_RUNS):
            t0 = time.perf_counter()
            model.act(obs)
            samples.append((time.perf_counter() - t0) * 1000)
    p95 = float(np.percentile(samples, 95))
    return GateResult("latency", PASS if p95 <= max_latency_ms else FAIL, p95, max_latency_ms, "p95 ms, batch=1, CPU")


def gate_drift(
    reference_path: Optional[str],
    current_path: Optional[str],
    fallback_path: Optional[str],
    threshold: float,
    require_data: bool,
) -> GateResult:
    """Share of drifted features between a reference and a current observation set.

    If only ``fallback_path`` exists the first/second halves of that file are
    compared. That is a *sanity check of the gate wiring*, not production drift
    detection, and the detail string says so.
    """
    note = ""
    if reference_path and current_path and os.path.exists(reference_path) and os.path.exists(current_path):
        ref_obs = np.load(reference_path)["obs"]
        cur_obs = np.load(current_path)["obs"]
    elif fallback_path and os.path.exists(fallback_path):
        data = np.load(fallback_path)
        obs = data["obs"]
        if "episode_ids" in data.files:
            # Split by whole episodes (even/odd) so both halves cover the task distribution.
            # Splitting rows in order would compare early vs late episodes and flag chance
            # differences between trajectories as drift.
            even = data["episode_ids"] % 2 == 0
            ref_obs, cur_obs = obs[even], obs[~even]
        else:
            idx = np.random.default_rng(0).permutation(len(obs))
            ref_obs, cur_obs = obs[idx[: len(obs) // 2]], obs[idx[len(obs) // 2 :]]
        note = "self-split of one dataset (wiring check, not production drift)"
    else:
        status = FAIL if require_data else SKIP
        return GateResult("drift", status, None, threshold, "no observation data available")

    try:
        import pandas as pd
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except ImportError:
        status = FAIL if require_data else SKIP
        return GateResult("drift", status, None, threshold, "evidently not installed")

    report = Report(metrics=[DataDriftPreset()])
    report.run(
        reference_data=pd.DataFrame(ref_obs, columns=FEATURE_NAMES),
        current_data=pd.DataFrame(cur_obs, columns=FEATURE_NAMES),
    )
    share = float(report.as_dict()["metrics"][0]["result"].get("share_of_drifted_columns", 0.0))
    return GateResult("drift", PASS if share < threshold else FAIL, share, threshold, note)


# ── Promotion ─────────────────────────────────────────────────────────────────
def promote(client: MlflowClient, model_name: str, mv) -> None:
    client.transition_model_version_stage(
        name=model_name, version=mv.version, stage="Production", archive_existing_versions=True
    )


def tag_version(client: MlflowClient, model_name: str, mv, results: List[GateResult], promoted: bool) -> None:
    for r in results:
        client.set_model_version_tag(model_name, mv.version, f"gate.{r.name}", r.status)
    client.set_model_version_tag(model_name, mv.version, "gate.promoted", str(promoted).lower())


# ── CLI ───────────────────────────────────────────────────────────────────────
def run_gates(client: MlflowClient, args: argparse.Namespace) -> Dict:
    mv = latest_staging(client, args.model_name)
    if mv is None:
        print(f"[gate] FAIL - no Staging version found for '{args.model_name}'")
        return {"model_name": args.model_name, "error": "no staging version", "promoted": False, "gates": []}

    print(f"[gate] Evaluating {args.model_name} v{mv.version} (run_id={mv.run_id})")
    ckpt_path = download_checkpoint(client, mv.run_id)

    results = [gate_accuracy(client, mv, args.max_loss)]
    if args.skip_success:
        results.append(GateResult("success", SKIP, None, args.min_success, "--skip-success"))
    else:
        results.append(gate_success(ckpt_path, args.min_success, args.success_episodes))
    results.append(gate_latency(ckpt_path, args.max_latency_ms))
    results.append(
        gate_drift(args.reference_data, args.current_data, args.data, args.drift_threshold, args.require_drift_data)
    )

    print("\n── promotion gates " + "─" * 41)
    for r in results:
        val = "n/a" if r.value is None else f"{r.value:.6g}"
        thr = "n/a" if r.threshold is None else f"{r.threshold:.6g}"
        print(f"[gate][{r.name:<8}] {r.status.upper():<7} value={val} threshold={thr} {r.detail}")
    print("─" * 60)

    blocked = [r.name for r in results if r.blocking]
    promoted = False
    if not blocked and not args.dry_run:
        promote(client, args.model_name, mv)
        promoted = True
        print(f"\n[gate] PROMOTED v{mv.version} to Production")
    elif not blocked:
        print("\n[gate] All gates passed (dry run, not promoting)")
    else:
        print(f"\n[gate] BLOCKED - failed gates: {blocked}")

    if not args.dry_run:
        tag_version(client, args.model_name, mv, results, promoted)

    return {
        "model_name": args.model_name,
        "version": mv.version,
        "run_id": mv.run_id,
        "gates": [asdict(r) for r in results],
        "blocked_by": blocked,
        "promoted": promoted,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Automated model promotion gate")
    p.add_argument("--model-name", default="manipulation-policy-prod")
    p.add_argument("--tracking-uri", default=None, help="MLflow tracking URI (default: env MLFLOW_TRACKING_URI)")
    p.add_argument("--max-loss", type=float, default=None, help="override the per-policy loss threshold")
    p.add_argument("--min-success", type=float, default=DEFAULT_MIN_SUCCESS)
    p.add_argument("--success-episodes", type=int, default=DEFAULT_SUCCESS_EPISODES)
    p.add_argument("--skip-success", action="store_true", help="skip the simulator rollout gate")
    p.add_argument("--max-latency-ms", type=float, default=DEFAULT_MAX_LATENCY_MS)
    p.add_argument("--drift-threshold", type=float, default=DEFAULT_DRIFT_THRESHOLD)
    p.add_argument("--data", default="data/demos.npz", help="fallback dataset (split in halves)")
    p.add_argument("--reference-data", default=None, help="reference observations (.npz with 'obs')")
    p.add_argument("--current-data", default=None, help="current/production observations (.npz with 'obs')")
    p.add_argument("--require-drift-data", action="store_true", help="fail (not skip) when drift data is missing")
    p.add_argument("--dry-run", action="store_true", help="evaluate gates but do not promote or tag")
    p.add_argument("--output", default=os.path.join(ROOT, "mlplatform", "registry", "gate_result.json"))
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.tracking_uri:
        mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()
    summary = run_gates(client, args)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2)
    return 0 if summary.get("gates") and not summary.get("blocked_by") else 1


if __name__ == "__main__":
    sys.exit(main())

# ML Platform - Design Document v2

This document covers the four platform components added in v2, which extend
the single-model serving stack into a **shared multi-tenant ML platform**.
The design is modelled on how large scientific computing environments
(CERN, ESRF, PSI) operate shared inference infrastructure across multiple
independent experiment teams.

---

## Architecture Overview

```
Training (any team)
  └── mlflow_tracking.py → MLflow Experiment + Run
        └── model_registry.py → Staging version in Model Registry
              └── mlplatform/registry/promotion_gate.py
                    ├── Gate 1: accuracy (final_loss <= threshold)
                    ├── Gate 2: latency (p95 <= budget_ms)
                    └── Gate 3: drift (Evidently, share_drifted < threshold)
                          └── [all pass] → Production version
                                └── mlplatform/serving/model_router.py
                                      ├── GET /models (all registered models)
                                      ├── GET /models/{name} (versions + stages)
                                      ├── POST /models/{name}/predict (Production)
                                      └── POST /models/{name}/{version}/predict (specific)
                                            └── Prometheus metrics (per model_name, version)
                                                  └── Grafana: platform_dashboard.json
                                                        (all models side by side)

Benchmarking (CI on every push)
  └── benchmarks/hetero/hetero_benchmark.py
        ├── Target 1: CPU float32
        ├── Target 2: GPU FP16 (skipped gracefully without CUDA)
        └── Target 3: ONNX Runtime (CPU + CUDA execution providers)
              └── results.md + results.json (committed back to repo)
```

---

## Component 1: Automated Promotion Gate

**File:** `mlplatform/registry/promotion_gate.py`

Implements three quality gates that must all pass before a Staging model
version is promoted to Production. This is the "evaluation" piece of the
ML lifecycle. See `docs/GATES.md` for the current thresholds, their rationale and known limits
(the table below shows the original three gates; the gate now also checks closed-loop task success).

| Gate | What it checks | Configurable via |
|---|---|---|
| Accuracy | `final_loss` logged in MLflow run | `--max-loss` |
| Latency | p95 CPU inference latency, batch=1 | `--max-latency-ms` |
| Drift | Evidently share of drifted features | `--drift-threshold` |

If any gate fails, the script exits non-zero, which blocks the CI `promotion-gate`
job from proceeding to the Docker build/push step.

The gate result is written to `mlplatform/registry/gate_result.json` and uploaded
as a CI artifact so it is auditable for every deployment.

```bash
# Manual promotion with gates
python mlplatform/registry/promotion_gate.py \
    --model-name manipulation-policy-prod \
    --max-loss 0.01 \
    --max-latency-ms 10.0 \
    --data data/demos.npz

# Dry-run (evaluate gates but do not promote)
python mlplatform/registry/promotion_gate.py \
    --model-name manipulation-policy-prod --dry-run
```

---

## Component 2: Multi-Model Serving Router

**File:** `mlplatform/serving/model_router.py`

Replaces the single-model `serve.py` with a shared inference platform that
can serve any registered model by name and version - no server restart or
redeployment required when a new model is registered.

**Key design decisions:**

In-process model cache keyed by `(model_name, version)`. Models are
downloaded from the MLflow artifact store on first request and kept in memory
for subsequent requests. This avoids cold-start latency on every prediction.

Dynamic routing by version. `POST /models/{name}/predict` always routes to
the Production version. `POST /models/{name}/{version}/predict` routes to any
specific version, enabling A/B testing and canary evaluation without changing
the Production pointer.

Per-model Prometheus labels. All metrics carry `model_name` and `version`
labels so the Grafana dashboard can show every model side by side without
any manual configuration.

```bash
# Start with Docker Compose
docker compose -f docker-compose.platform.yml up --build

# List all registered models
curl http://localhost:8001/models

# Predict with Production version
curl -X POST http://localhost:8001/models/manipulation-policy-prod/predict \
     -H "Content-Type: application/json" \
     -d '{"observation": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}'

# Predict with version 2 specifically (A/B test)
curl -X POST http://localhost:8001/models/manipulation-policy-prod/2/predict \
     -H "Content-Type: application/json" \
     -d '{"observation": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}'
```

---

## Component 3: Heterogeneous Inference Benchmark Harness

**File:** `benchmarks/hetero/hetero_benchmark.py`

Benchmarks any registered model across three compute targets in a single run.
This directly addresses the job requirement to "benchmark AI use cases across
heterogeneous computing infrastructures."

| Target | Description | Available |
|---|---|---|
| `cpu_fp32` | Standard PyTorch float32 on CPU | Always |
| `gpu_fp16` | Half-precision on CUDA GPU | When CUDA device present |
| `onnx_runtime` | ONNX Runtime with CPU/CUDA providers | When onnx + onnxruntime installed |

The harness runs in CI on every push to main. Results are committed back to
the repo as `benchmarks/hetero/results.md` (human-readable) and
`benchmarks/hetero/results.json` (machine-readable, for trend tracking).

In CI mode (`--ci`), the job fails if any batch-1 target exceeds the
configured p95 latency budget, preventing latency regressions from reaching
Production.

```bash
# Benchmark a checkpoint across all targets
python benchmarks/hetero/hetero_benchmark.py \
    --checkpoint checkpoints/bc_policy.pt \
    --latency-budget-ms 10.0 \
    --ci

# Benchmark the Production version from the registry
python benchmarks/hetero/hetero_benchmark.py \
    --model-name manipulation-policy-prod
```

---

## Component 4: Multi-Model Grafana Dashboard

**File:** `monitoring/grafana/platform_dashboard.json`

A Grafana dashboard that shows all registered models side by side. It is
auto-provisioned when the Docker Compose stack starts - no manual import step.

**Panels:**
- Platform-level: total throughput (req/s), error rate, number of active models
- Per-model latency: p50/p95/p99 for every model on the same chart
- Per-model throughput: requests/s per model
- Per-model error rate: with a red threshold at 5%
- Version table: all-time request counts per model and version

The dashboard uses the `model_name` and `version` Prometheus labels emitted by
the model router, so new models appear automatically without editing the dashboard.

---

## CI Pipeline (`.github/workflows/ci.yml`)

A unified four-stage pipeline on every push to main:

```
push to main
  │
  ├── 1. test - pytest unit tests
  │
  ├── 2. benchmark - hetero_benchmark.py (CPU in CI; GPU on self-hosted runner)
  │ └── commits benchmarks/hetero/results.md + results.json back to repo
  │
  ├── 3. promotion-gate - syntax validation only in CI (see note below)
  │ └── uploads gate_result.json as CI artifact
  │
  └── 4. build-and-push - Docker images to GHCR (platform-server + policy-server)
```

**Note on the promotion gate in CI:** The full gate (accuracy + latency + drift)
requires a live MLflow server with a registered model, which is not available in
ephemeral GitHub-hosted runners. CI validates syntax and CLI parsing only.
Run the full gate locally after training:

```bash
python mlplatform/registry/promotion_gate.py \
  --model-name manipulation-policy-prod \
  --data data/demos.npz
```

---

## Quick Start

```bash
# 1. Train and register a model
python generate_demos.py
python mlflow/mlflow_tracking.py --policy bc --data data/demos.npz

# 2. Run promotion gate (evaluates and promotes to Production)
python mlplatform/registry/promotion_gate.py \
    --model-name manipulation-policy-prod \
    --data data/demos.npz

# 3. Start the full platform stack
docker compose -f docker-compose.platform.yml up --build

# 4. List models
curl http://localhost:8001/models

# 5. Predict
curl -X POST http://localhost:8001/models/manipulation-policy-prod/predict \
     -H "Content-Type: application/json" \
     -d '{"observation": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}'

# 6. Run heterogeneous benchmark
python benchmarks/hetero/hetero_benchmark.py \
    --checkpoint checkpoints/bc_policy.pt

# 7. Open dashboards
# Grafana: http://localhost:3000 (ML Platform dashboard auto-loaded)
# MLflow: http://localhost:5000
# Platform: http://localhost:8001/docs
```

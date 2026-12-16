# manipulation-policy-pipeline

A small, self-contained ML platform for robot manipulation policies: train a policy, register it in MLflow,
promote it to production only if it passes automated quality gates, serve any registered model and version behind one
API, and deploy it per team on Kubernetes with autoscaling, quotas and metrics.

It is built around a lightweight 2-D "push the object to the goal" simulator and two policies (Behavioural Cloning and a
Diffusion Policy), so everything runs on a laptop CPU with no robotics dependencies. The platform pieces are the point;
the task is deliberately simple.

## Contents

- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Benchmark results](#benchmark-results)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## Features

- **Promotion gates.** A new model version moves from *Staging* to *Production* only if it passes four checks:
  loss threshold, closed-loop task success in the simulator, p95 latency, and data drift (Evidently). Verdicts are stored
  as MLflow tags and in a JSON report; a blocked model leaves Production untouched; `rollback` restores the previous version.
  Details and thresholds: [docs/GATES.md](docs/GATES.md).
- **Multi-model serving router.** One FastAPI service serves any registered model: the Production version, or a specific
  version for A/B tests and canaries. Stage lookups are cached briefly, loaded models sit in a bounded LRU cache, and
  Prometheus metrics count successes and errors per model and version.
- **Kubernetes deployment.** A Helm chart for one team per namespace: Deployment, Service, HPA, PodDisruptionBudget,
  ResourceQuota, optional NetworkPolicy and GPU scheduling, with example overlays for two tenants, a GPU node and a local
  [kind](https://kind.sigs.k8s.io/) cluster.
- **Observability.** Prometheus recording and alert rules, a Grafana dashboard, Evidently drift reports, health and
  readiness endpoints. Runbook and targets: [docs/OPERATIONS.md](docs/OPERATIONS.md).
- **Performance tooling.** An inference benchmark (PyTorch CPU/GPU, ONNX Runtime CPU/INT8/CUDA, plus TensorRT where its libraries are installed) and a training
  throughput study (data loading, mixed precision, `torch.compile`, multi-GPU DDP, profiler traces).
- **Load testing.** An open-loop HTTP load generator (`scripts/loadtest.py`) that reports p50/p95/p99 and error rate.
- **Tested.** 26 automated tests, including the gate and router against a real (SQLite) MLflow registry.
  CI runs lint, tests, an end-to-end promote / block / rollback scenario, Helm validation and a CPU benchmark.

## Installation

Requires Python 3.11 or newer.

```bash
git clone https://github.com/Nawfal-AI/manipulation-policy-pipeline.git
cd manipulation-policy-pipeline
python -m venv .venv && source .venv/bin/activate

pip install torch            # on a Linux machine without a GPU: add --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt onnxscript

make test                    # 26 tests, about 30 seconds
```

Optional tools: Docker (compose stack and images), Helm and kubectl (Kubernetes), kind (local cluster).

## Usage

### 1. Train a policy and register it

```bash
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db     # any MLflow tracking URI works

python generate_demos.py                           # scripted expert demonstrations -> data/demos.npz
python mlflow/mlflow_tracking.py --policy bc       # trains, logs to MLflow, registers a Staging version
mlflow ui --port 5000                              # optional: browse runs and the model registry
```

![MLflow experiments](docs/screenshots/mlflow_experiments.png)

### 2. Run the promotion gate

```bash
python mlplatform/registry/promotion_gate.py --dry-run   # evaluate only
python mlplatform/registry/promotion_gate.py             # promote if every gate passes (exit code 1 if blocked)
python mlflow/model_registry.py rollback                 # restore the previous Production version
```

Example output for an under-trained model:

```
[gate][accuracy] FAIL    value=0.00172338 threshold=0.0005 policy_type=bc
[gate][success ] FAIL    value=0.02 threshold=0.8 50 episodes
[gate][latency ] PASS    value=0.0248791 threshold=10 p95 ms, batch=1, CPU
[gate][drift   ] PASS    value=0 threshold=0.5 self-split of one dataset (wiring check, not production drift)
[gate] BLOCKED - failed gates: ['accuracy', 'success']
```

`bash scripts/gate_e2e.sh` runs the whole scenario (promote a good model, block a bad one, roll back) on a throw-away registry.

### 3. Serve models

```bash
uvicorn mlplatform.serving.model_router:app --port 8001      # same MLFLOW_TRACKING_URI as above

curl localhost:8001/models
curl -X POST localhost:8001/models/manipulation-policy-prod/predict \
     -H "Content-Type: application/json" \
     -d '{"observation": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}'
curl -X POST localhost:8001/models/manipulation-policy-prod/2/predict ...   # a specific version
```

| Endpoint | Purpose |
|---|---|
| `GET /models`, `GET /models/{name}` | registered models and their versions / stages |
| `POST /models/{name}/predict` | inference with the Production version |
| `POST /models/{name}/{version}/predict` | a specific version (`staging` also accepted): A/B tests, canaries |
| `GET /health`, `GET /ready`, `GET /metrics` | liveness, readiness (registry reachable), Prometheus metrics |

A single-model server for one checkpoint is also available: `CHECKPOINT_PATH=checkpoints/bc_policy.pt uvicorn serve:app`.

### 4. Full local stack (Docker)

```bash
docker compose -f docker-compose.platform.yml up --build
```

Starts the router, MLflow, Prometheus (with the alert rules) and Grafana (`localhost:3000`).

### 5. Deploy on Kubernetes

```bash
kubectl create namespace team-vision
kubectl -n team-vision create configmap policy-checkpoint --from-file=bc_policy.pt=checkpoints/bc_policy.pt

helm install vision k8s/helm/manipulation-policy -n team-vision \
  -f k8s/helm/manipulation-policy/values-team-vision.yaml \
  --set checkpoint.source=configMap --set checkpoint.configMapName=policy-checkpoint
# GPU node: add  -f k8s/helm/manipulation-policy/values-gpu.yaml
```

To exercise the chart on a local cluster (two tenants, HPA scale-out under load, rolling update, rollback, pod kill):

```bash
kind create cluster --config k8s/kind/kind-config.yaml
bash scripts/k8s_e2e.sh          # writes what it observes to evidence/k8s/
```

The same scenario runs from the repository's *Kubernetes e2e (kind)* GitHub Actions workflow.

### 6. Load test and benchmarks

```bash
python scripts/loadtest.py --url http://localhost:8001/models/manipulation-policy-prod/predict --stages 20:10,100:20

python benchmarks/hetero/hetero_benchmark.py --checkpoint checkpoints/bc_policy.pt   # inference benchmark
python benchmarks/training/run_matrix.py --quick                                      # training study (CPU smoke test)
```

For GPU numbers, run `scripts/gpu_run.sh` on a GPU machine or `notebooks/kaggle_gpu_run.ipynb` on Kaggle.

## Configuration

| Variable | Default | Used by | Meaning |
|---|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` (router) | all MLflow tools | tracking / registry location |
| `RESOLVE_TTL_SECONDS` | `10` | router | how long a stage-to-version lookup is cached; bounds how fast a promotion or rollback takes effect |
| `MODEL_CACHE_SIZE` | `8` | router | maximum model versions held in memory |
| `MLFLOW_HTTP_REQUEST_MAX_RETRIES` / `_BACKOFF_FACTOR` / `_TIMEOUT` | `2` / `0.5` / `5` | router | bounded MLflow retries so probes fail in seconds |
| `CHECKPOINT_PATH` | `checkpoints/bc_policy.pt` | `serve.py` | checkpoint for the single-model server |

Gate thresholds are command-line flags (`--max-loss`, `--min-success`, `--max-latency-ms`, `--drift-threshold`,
`--reference-data`, `--current-data`, `--require-drift-data`); see `python mlplatform/registry/promotion_gate.py --help`.
Helm values are documented in `k8s/helm/manipulation-policy/values.yaml`.

## Benchmark results

Measured on 2x Tesla T4 (Kaggle). Full tables, method and hardware:
[inference](benchmarks/hetero/results.md), [training, small workload](benchmarks/training/results_small/results.md),
[training, large workload](benchmarks/training/results_large/results.md). Numbers are from single runs on shared
hardware; repeat-to-repeat variation is a few percent for single-GPU rows and larger for multi-GPU.

**Inference (BC policy, a tiny MLP).** At batch 1, ONNX Runtime on CPU is fastest (0.017 ms p50, against 0.085 ms for
ONNX Runtime CUDA and 0.132 ms for PyTorch GPU fp16): at this model size the GPU is dominated by launch overhead.
At batch 256, ONNX Runtime CPU and CUDA tie at about 2.0M samples/s, ahead of PyTorch GPU fp16 (1.7M) and CPU fp32 (1.4M).
INT8 dynamic quantisation was slower than fp32 for this model. The TensorRT row is reported as skipped because
the TensorRT libraries were not available on the test machine.

**Training throughput (median of 3 runs).**

| Workload | Baseline | Best single GPU | 2 GPUs (DDP) |
|---|---|---|---|
| Large (hidden 2048, batch 4096) | 86k samples/s | 587k (fp16 AMP, 6.8x) | 922k (79% scaling efficiency; 68% in an earlier run) |
| Small (hidden 256, batch 256) | 88k samples/s | 167k (data preloaded on GPU, 1.9x) | 165k (no gain) |

On the large workload mixed precision is the big win and `torch.compile` adds nothing (0.99x). On the small workload
data-loader workers, AMP and `torch.compile` all made things slower: a tiny network is launch-bound.

## Repository layout

```
mlplatform/registry/promotion_gate.py   promotion gates, audit tags, JSON report
mlplatform/serving/model_router.py      multi-model serving router
mlflow/                                 training with tracking, registry helper (list, promote, best, rollback)
models.py, envs/, generate_demos.py     policies, 2-D simulator, expert demonstrations
k8s/helm/manipulation-policy/           Helm chart and values overlays;  k8s/kind/  local cluster config
monitoring/                             Prometheus config and alert rules, Grafana dashboard, drift monitor
benchmarks/hetero/, benchmarks/training/   inference benchmark, training throughput study
scripts/                                gate_e2e.sh, k8s_e2e.sh, loadtest.py, gpu_run.sh
tests/                                  pytest suite
docs/                                   GATES.md, OPERATIONS.md, screenshots
ansible/                                deployment of the stack to a Linux host
```

Design notes: [PLATFORM_DESIGN.md](PLATFORM_DESIGN.md), [PLATFORM_DESIGN_V2.md](PLATFORM_DESIGN_V2.md),
[DEPLOYMENT_RUNBOOK.md](DEPLOYMENT_RUNBOOK.md).

## Limitations

- The task is a 2-D simulation and the policies are small MLPs: this demonstrates the platform, not a robot result.
- The accuracy gate uses training loss. MLflow registry *stages* are deprecated upstream, so `mlflow<3` is pinned;
  moving to model aliases is the next step.
- Checkpoints are mounted into pods (ConfigMap, PVC or hostPath); pods do not pull from the registry themselves.
- The drift gate only compares two datasets you give it; with a single file it splits by episode as a wiring check.
- The Helm chart is linted and rendered in CI. The Kubernetes scenario (`scripts/k8s_e2e.sh`) is provided to exercise it on
  a real cluster; results of such a run are not included in this repository yet.

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Before opening a PR:

```bash
make lint test
```

## License

[MIT](LICENSE)

## Acknowledgements

Built with [PyTorch](https://pytorch.org/), [MLflow](https://mlflow.org/), [FastAPI](https://fastapi.tiangolo.com/),
[ONNX Runtime](https://onnxruntime.ai/), [Evidently](https://www.evidentlyai.com/),
[Prometheus](https://prometheus.io/), [Grafana](https://grafana.com/), [Helm](https://helm.sh/) and
[kind](https://kind.sigs.k8s.io/). The diffusion policy follows *Diffusion Policy: Visuomotor Policy Learning via Action
Diffusion* (Chi et al., 2023).

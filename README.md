# manipulation-policy-pipeline

**A shared, multi-tenant ML platform for robotics policy learning.** It trains manipulation policies
(Behavioural Cloning and a Diffusion Policy), registers them in MLflow, promotes them to Production only
through automated quality gates, serves any registered model/version through one router, and deploys per-team
to Kubernetes with autoscaling, quotas, metrics and alerts.

Everything in this README is something you can run or that CI runs; the **Evidence** table says which.

---

## Evidence: what is verified, and how

| Claim | How it is verified | Where |
|---|---|---|
| Gate **promotes** a good model, **blocks** a bad one (Production untouched), and **rolls back** | `scripts/gate_e2e.sh` against a real MLflow registry; also pytest | CI job `gate-e2e` (uploads `gate_e2e.txt`), `tests/test_gate.py` |
| Gate checks accuracy, closed-loop task success, p95 latency and drift, and records verdicts as MLflow tags | 26 automated tests incl. a shifted-distribution drift test | `tests/`, `docs/GATES.md` |
| Multi-model router: Production vs pinned-version routing (A/B), promotion takes effect, bounded LRU cache, error metrics without label-cardinality blow-up | `tests/test_router.py` | CI job `test` |
| Helm chart renders and schema-validates for two tenants, a GPU overlay and a kind overlay | `helm lint`, `helm template`, `kubeconform` | CI job `helm` |
| HPA scale-out, zero-downtime rolling update, `helm rollback`, pod-kill recovery on a real cluster | `scripts/k8s_e2e.sh` in a kind cluster; uploads HPA timeline, load-test tables, helm history | Workflow **Kubernetes e2e (kind)** (manual / weekly) |
| Prometheus SLO recording rules and alerts | PromQL parsed; rules mounted in `docker-compose.platform.yml` | `monitoring/alerts.yml`, `docs/OPERATIONS.md` |
| Inference benchmark: CPU fp32, GPU fp16, ONNX Runtime CPU / INT8 / CUDA EP, plus a TensorRT EP row when the TensorRT libraries are installed (otherwise reported as skipped), with hardware recorded | `benchmarks/hetero/hetero_benchmark.py` (CI writes CPU-runner results to `results_ci_cpu.md`; GPU rows come from `scripts/gpu_run.sh` / the Kaggle notebook into `results.md`) | `benchmarks/hetero/results.md`, `benchmarks/hetero/results_ci_cpu.md`, `benchmarks/results.md` (Tesla T4) |
| Training-throughput study: data loading, AMP, `torch.compile`, DDP scaling, profiler traces | `benchmarks/training/run_matrix.py` (`--quick` runs on CPU) | `benchmarks/training/README.md` |

Measured on a Tesla T4 (`benchmarks/results.md`, batch 1): ONNX Runtime 0.012 ms p50 vs 0.134 ms for PyTorch fp32 (about 11x).
fp16 and `torch.compile` gave no gain for this very small MLP; the benchmark reports that as is.

---

## Platform architecture

```
Training (any team)
  └── mlflow/mlflow_tracking.py → MLflow experiment + run → Staging version in the registry
        └── mlplatform/registry/promotion_gate.py
              ├── accuracy  final_loss vs a per-policy threshold
              ├── success   closed-loop success rate in the PushEnv simulator
              ├── latency   p95 batch-1 inference vs budget
              └── drift     Evidently, reference vs current observations
                    └── all pass → Production   (verdicts stored as MLflow tags; `model_registry.py rollback` undoes it)
                          └── mlplatform/serving/model_router.py  (FastAPI)
                                ├── GET  /models, /models/{name}
                                ├── POST /models/{name}/predict            Production
                                ├── POST /models/{name}/{version}/predict  A/B, canary, "staging"
                                └── /health  /ready  /metrics → Prometheus (alerts.yml) → Grafana

Kubernetes (k8s/helm/manipulation-policy): one release per team namespace
  Deployment + HPA + PDB + Service, ResourceQuota/LimitRange, NetworkPolicy, optional GPU scheduling

CI (.github/workflows/ci.yml): lint → tests → gate e2e → helm validate → benchmark → build, push
```

---

## 📸 Screenshots

### MLflow Experiment Tracking
![MLflow Experiments](docs/screenshots/mlflow_experiments.png)

### MLflow Run - Loss Curve and Parameters
![MLflow Run](docs/screenshots/mlflow_run_overview.png)

### MLflow Loss Curve
![Loss Curve](docs/screenshots/mlflow_loss_curve.png)

### Model Registry - Version 1 Registered
![Model Registry](docs/screenshots/mlflow_registry_version.png)

### Data Drift Report (Evidently)
![Drift Report](docs/screenshots/drift_report.png)

---

## Quick start

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt onnxscript
make test
```

### 1. Train and register a model
```bash
python generate_demos.py
python mlflow/mlflow_tracking.py --policy bc --data data/demos.npz      # registers a Staging version
mlflow ui --port 5000
```
Use `--tracking-uri sqlite:///mlflow.db` (or `MLFLOW_TRACKING_URI`) to pick the registry.

### 2. Run the promotion gate
```bash
python mlplatform/registry/promotion_gate.py --model-name manipulation-policy-prod --dry-run
python mlplatform/registry/promotion_gate.py --model-name manipulation-policy-prod
python mlflow/model_registry.py rollback        # restore the previous Production version
```
Thresholds and their rationale: [docs/GATES.md](docs/GATES.md). The full promote / block / roll back scenario: `bash scripts/gate_e2e.sh`.

### 3. Start the platform stack
```bash
docker compose -f docker-compose.platform.yml up --build
```
| Service | URL |
|---|---|
| Platform API | http://localhost:8001/docs |
| MLflow | http://localhost:5000 |
| Prometheus (rules + alerts) | http://localhost:9090 |
| Grafana (admin / admin) | http://localhost:3000 |

```bash
curl http://localhost:8001/models
curl -X POST http://localhost:8001/models/manipulation-policy-prod/predict \
     -H "Content-Type: application/json" -d '{"observation": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8]}'
curl -X POST http://localhost:8001/models/manipulation-policy-prod/2/predict ...   # a specific version
python scripts/loadtest.py --url http://localhost:8001/models/manipulation-policy-prod/predict --stages 20:10,100:20
```

### 4. Deploy per team on Kubernetes
```bash
kubectl create ns team-vision
kubectl -n team-vision create configmap policy-checkpoint --from-file=bc_policy.pt=checkpoints/bc_policy.pt
helm install vision k8s/helm/manipulation-policy -n team-vision \
  -f k8s/helm/manipulation-policy/values-team-vision.yaml \
  --set checkpoint.source=configMap --set checkpoint.configMapName=policy-checkpoint
# GPU node:  add  -f k8s/helm/manipulation-policy/values-gpu.yaml
```
Local cluster with the full scenario (HPA load test, rolling update, rollback, pod kill):
`kind create cluster --config k8s/kind/kind-config.yaml && bash scripts/k8s_e2e.sh`.

### 5. Benchmarks
```bash
python benchmarks/hetero/hetero_benchmark.py --checkpoint checkpoints/bc_policy.pt        # inference
python benchmarks/training/run_matrix.py --quick                                          # training study
bash scripts/gpu_run.sh                                                                   # everything, on a GPU box
```

### 6. Drift monitoring and Ansible
```bash
python monitoring/drift/drift_monitor.py --reference data/demos.npz --production data/demos.npz --output monitoring/drift/drift_report.html
ansible-playbook ansible/playbook.yml -i ansible/inventory.ini     # see ansible/README.md
```

---

## Repository structure

```
mlplatform/registry/promotion_gate.py   automated gate (accuracy, success, latency, drift) + audit tags
mlplatform/serving/model_router.py      multi-model router: TTL resolve cache, LRU model cache, metrics
mlflow/                                 training with tracking, registry helper (list, promote, best, rollback)
k8s/helm/manipulation-policy/           chart + values for two tenants, GPU, kind
k8s/kind/                               kind cluster config (NodePorts for load tests)
monitoring/                             Prometheus config + alerts.yml, Grafana dashboard, Evidently drift
benchmarks/hetero/                      inference benchmark (CPU / fp16 / ORT CPU, INT8, CUDA, TensorRT)
benchmarks/training/                    training throughput study (data loading, AMP, compile, DDP, profiler)
scripts/                                gate_e2e.sh, k8s_e2e.sh, loadtest.py, gpu_run.sh, ci_generate_checkpoint.py
tests/                                  26 tests incl. gate and router against a real SQLite MLflow registry
docs/                                   GATES.md, OPERATIONS.md (SLOs, runbook), screenshots
ansible/                                full-stack deployment to a Linux host
```

Design notes: [PLATFORM_DESIGN.md](PLATFORM_DESIGN.md), [PLATFORM_DESIGN_V2.md](PLATFORM_DESIGN_V2.md), [DEPLOYMENT_RUNBOOK.md](DEPLOYMENT_RUNBOOK.md).

---

## Limitations

- The task is a 2-D simulated pick-and-carry, and the policies are small MLPs. This is a platform demonstration, not a robot result.
- The accuracy gate uses training loss; MLflow registry *stages* are deprecated upstream, so `mlflow<3` is pinned (migration to aliases is the next step).
- Model checkpoints are mounted into pods (ConfigMap / PVC / hostPath); there is no automatic pull from the registry into the serving pods yet.
- GPU and Kubernetes results exist only for the runs whose artifacts are linked above; nothing is extrapolated.

## Contributing and licence

See [CONTRIBUTING.md](CONTRIBUTING.md). MIT licence.

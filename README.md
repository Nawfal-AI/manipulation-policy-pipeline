# 🤖 manipulation-policy-pipeline

**A shared multi-tenant ML platform for robotics policy learning** — covering
multi-model serving, automated promotion gates, heterogeneous inference
benchmarking, experiment tracking, Kubernetes orchestration, full observability,
CI/CD, and automated deployment.

Trains manipulation policies (Behavioural Cloning and Diffusion Policy), then
wraps them in a production-grade shared platform that demonstrates the full ML
lifecycle from training to live monitoring — designed around the operational
model of large scientific institutions where multiple independent teams share
one inference infrastructure.

---

## ✨ What this demonstrates

| Capability | Technology |
|---|---|
| Policy training (BC + Diffusion Policy) | PyTorch |
| Experiment tracking + model registry | MLflow |
| **Automated promotion gate** (accuracy · latency · drift) | **MLflow + Evidently AI** |
| **Multi-model serving router** (any registered model, any version) | **FastAPI** |
| **Heterogeneous inference benchmark** (CPU · GPU FP16 · ONNX RT) | **PyTorch · ONNXRuntime** |
| GPU inference optimisation | FP16 · torch.compile · ONNX opset 18 |
| Data drift monitoring | Evidently AI |
| Containerisation | Docker |
| Orchestration + auto-scaling | Kubernetes · HPA |
| Multi-team isolation | Helm (per-namespace) |
| Observability (all models side by side) | Prometheus · Grafana |
| CI/CD (test → benchmark → gate → push) | GitHub Actions |
| Automated deployment | Ansible |

---

## 🏗 Platform architecture

```
Training (any team)
  └── mlflow_tracking.py  →  MLflow Experiment + Run
        └── model_registry.py  →  Staging version in Model Registry
              └── platform/registry/promotion_gate.py
                    ├── Gate 1: accuracy    (final_loss ≤ threshold)
                    ├── Gate 2: latency     (p95 ≤ budget_ms)
                    └── Gate 3: drift       (Evidently, share_drifted < threshold)
                          └── [all pass] → Production version
                                └── platform/serving/model_router.py
                                      ├── GET  /models              (list all models + stages)
                                      ├── GET  /models/{name}       (versions + metadata)
                                      ├── POST /models/{name}/predict          (Production)
                                      └── POST /models/{name}/{version}/predict (A/B testing)
                                            └── Prometheus metrics per model_name + version
                                                  └── Grafana: all models side by side

CI (every push to main)
  └── test → hetero benchmark → gate (syntax validation) → Docker build/push
                └── benchmarks/hetero/results.md  (committed back to repo)
  Note: full promotion gate (accuracy + latency + drift) is run locally against
  a live MLflow registry — see PLATFORM_DESIGN_V2.md for instructions.
```

---

## 📸 Screenshots

### MLflow Experiment Tracking
![MLflow Experiments](docs/screenshots/mlflow_experiments.png)

### MLflow Run — Loss Curve and Parameters
![MLflow Run](docs/screenshots/mlflow_run_overview.png)

### MLflow Loss Curve
![Loss Curve](docs/screenshots/mlflow_loss_curve.png)

### Model Registry — Version 1 Registered
![Model Registry](docs/screenshots/mlflow_registry_version.png)

### Data Drift Report (Evidently)
![Drift Report](docs/screenshots/drift_report.png)

---

## 🚀 Quick start

### 1. Train and register a model
```bash
pip install -r requirements.txt
python generate_demos.py
python mlflow/mlflow_tracking.py --policy bc --data data/demos.npz
mlflow ui --port 5000
```

### 2. Run the promotion gate (evaluates and promotes to Production)
```bash
python platform/registry/promotion_gate.py \
  --model-name manipulation-policy-prod \
  --data data/demos.npz
```
Gate result is written to `platform/registry/gate_result.json`.
Use `--dry-run` to evaluate gates without promoting.

### 3. Start the full platform stack (multi-model router + all services)
```bash
docker compose -f docker-compose.platform.yml up --build
```

| Service | URL |
|---|---|
| **Platform API (multi-model)** | http://localhost:8001/docs |
| MLflow UI | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana (all-models dashboard) | http://localhost:3000 |

### 4. List all registered models
```bash
curl http://localhost:8001/models
```

### 5. Predict with the Production version
```bash
curl -X POST http://localhost:8001/models/manipulation-policy-prod/predict \
     -H "Content-Type: application/json" \
     -d '{"observation": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}'
```

### 6. Predict with a specific version (A/B testing)
```bash
curl -X POST http://localhost:8001/models/manipulation-policy-prod/2/predict \
     -H "Content-Type: application/json" \
     -d '{"observation": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}'
```

### 7. Run the heterogeneous inference benchmark
```bash
python benchmarks/hetero/hetero_benchmark.py \
  --checkpoint checkpoints/bc_policy.pt \
  --latency-budget-ms 10.0
```
Results are written to `benchmarks/hetero/results.md` and `results.json`.
See [benchmarks/hetero/results.md](benchmarks/hetero/results.md) for the latest numbers.

### 8. Run drift monitoring
```bash
python monitoring/drift/drift_monitor.py \
  --reference data/demos.npz \
  --production data/demos.npz \
  --output monitoring/drift/drift_report.html
```

### 9. Deploy to any Ubuntu server via Ansible
```bash
pip install ansible
ansible-galaxy collection install community.docker
ansible-playbook ansible/playbook.yml -i ansible/inventory.ini
```
See [ansible/README.md](ansible/README.md) for local Docker test instructions.

### 10. Kubernetes (original single-model stack)
```bash
kubectl apply -f k8s/
kubectl port-forward svc/grafana 3000:3000
```

---

## 🔧 Repository structure

```
manipulation-policy-pipeline/
│
├── platform/                          ← NEW: shared ML platform layer
│   ├── registry/
│   │   └── promotion_gate.py          ← automated gate: accuracy · latency · drift
│   └── serving/
│       └── model_router.py            ← multi-model FastAPI router
│
├── benchmarks/
│   ├── hetero/
│   │   └── hetero_benchmark.py        ← NEW: CPU · GPU FP16 · ONNX benchmark harness
│   ├── inference_benchmark.py         ← original single-model GPU benchmark
│   └── results.md                     ← benchmark results (committed by CI)
│
├── monitoring/
│   ├── grafana/
│   │   ├── platform_dashboard.json    ← NEW: all-models Grafana dashboard (auto-provisioned)
│   │   └── provisioning/              ← NEW: Grafana auto-provisioning config
│   ├── drift/
│   │   └── drift_monitor.py
│   ├── prometheus.yml                 ← original single-model scrape config
│   └── prometheus.platform.yml        ← NEW: multi-model scrape config
│
├── mlflow/
│   ├── mlflow_tracking.py
│   └── model_registry.py
│
├── .github/workflows/
│   └── ci.yml                         ← unified: test → benchmark → gate (syntax) → Docker push
│
├── scripts/
│   └── ci_generate_checkpoint.py      ← CI helper: trains minimal checkpoint for benchmark
│
├── k8s/helm/manipulation-policy/      ← Helm chart: per-team namespace isolation
├── ansible/                           ← full-stack automated deployment
│
├── train_policy.py
├── models.py
├── serve.py                           ← original single-model server (unchanged)
├── evaluate_policy.py
├── generate_demos.py
├── docker-compose.yml                 ← original single-model stack
├── docker-compose.platform.yml        ← NEW: full platform stack
├── Dockerfile                         ← original
├── Dockerfile.platform                ← NEW: platform server image
├── requirements.txt
├── requirements-platform.txt          ← NEW: platform dependencies
├── PLATFORM_DESIGN.md                 ← multi-tenant design notes
├── PLATFORM_DESIGN_V2.md              ← NEW: v2 architecture document
└── DEPLOYMENT_RUNBOOK.md
```

---

## ⚙️ Generating checkpoints

Checkpoint `.pt` files are excluded from the repository (too large for GitHub).
Regenerate them locally in under 2 minutes:

```bash
pip install -r requirements.txt
python generate_demos.py                                         # generates data/demos.npz
python mlflow/mlflow_tracking.py --policy bc --data data/demos.npz
# checkpoint saved to checkpoints/bc_policy.pt
```

---

## Helm chart — multi-team isolated deployment

The `k8s/helm/manipulation-policy/` chart packages the full serving stack
(Deployment, Service, HPA, Prometheus scrape annotations) so any team can
deploy their own isolated instance:

```bash
helm install my-policy k8s/helm/manipulation-policy \
  --namespace my-team \
  --create-namespace \
  --set image.tag=abc123

helm upgrade my-policy k8s/helm/manipulation-policy \
  --namespace my-team \
  --set image.tag=def456

helm uninstall my-policy --namespace my-team
```

Values you can override per team: `image.tag`, `replicaCount`, `resources.*`,
`autoscaling.*`, `checkpoint.path`, `priorityClassName`.
See `k8s/helm/manipulation-policy/values.yaml` for all options.

---

## 📄 License
MIT

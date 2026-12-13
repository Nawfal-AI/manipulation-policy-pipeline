# Operating the platform

Everything below is about what is *implemented in this repository*. Targets are initial values to tune from
measurements; they are not claims about measured production behaviour.

## Service level objectives (targets)

| SLI | target | metric | alert |
|---|---|---|---|
| Availability of prediction requests | 99% non-error over 5 min | `platform:request_error_ratio:rate5m` | `PlatformHighErrorRate` (> 5% for 5 min, critical) |
| End-to-end latency | p95 < 250 ms | `platform:request_duration_seconds:p95_5m` | `PlatformHighLatencyP95` (10 min, warning) |
| Registry reachable | no errors | `platform_registry_errors_total` | `PlatformRegistryErrors` |
| Scrape target up | up | `up{job="ml-platform"}` | `PlatformDown` |

Rules live in `monitoring/alerts.yml` (mounted by `docker-compose.platform.yml`). Replace the targets with values
derived from `loadtest.md` once you have run `scripts/loadtest.py` against your deployment.

## Health model

- `/health` (liveness): process is up; never touches MLflow, so a registry outage does not restart pods.
- `/ready` (readiness): the registry answers. The policy server's `/ready` is 503 until a checkpoint is loaded, so a pod
  without weights receives no traffic.
- MLflow HTTP retries are bounded (2 retries, 5 s timeout) so a probe fails in seconds, not minutes.

## Runbook

### PlatformDown
1. `kubectl -n <ns> get pods` / `docker compose ps`: crash-looping? 2. `kubectl logs` for the traceback. 3. If it started after a
deploy: `helm rollback <release> <revision>`.

### PlatformHighErrorRate
1. Which label? `sum by (model_name, version, status)(rate(platform_requests_total[5m]))`. `model_name="unknown"` means
requests for names that do not resolve: a client bug (404s) rather than an outage. 2. Errors on one `version`: pin traffic back
with `python mlflow/model_registry.py rollback`. 3. 503s: check `/ready` and `platform_registry_errors_total`.

### PlatformHighLatencyP95
1. Compare `platform_inference_latency_seconds` (model only) with `platform_request_duration_seconds` (end to end). If only the
latter is high, time is going to registry resolution or cold model loads: check `platform_model_load_seconds` and
`platform_models_cached` (cache thrash if `MODEL_CACHE_SIZE` is smaller than the number of live versions). 2. If both are high:
CPU saturation. `kubectl top pods`, `kubectl get hpa`; is the HPA at `maxReplicas`? Raise it or the CPU limit. 3. `platform_inflight_requests` shows queueing.

### PlatformRegistryErrors
MLflow is unreachable or slow. Cached models keep serving; new versions and promotions will not resolve until it is back.

## Capacity and scaling
HPA on CPU utilisation (`autoscaling.*` in the chart) with fast scale-up and a 120 s scale-down window. Resolution results are cached
for `RESOLVE_TTL_SECONDS` (default 10 s), so a promotion reaches all replicas within that window.

## Multi-tenancy
One release per team namespace (`values-team-*.yaml`): per-team `ResourceQuota` + `LimitRange`, optional `NetworkPolicy`, own HPA and PDB.

## Evidence you can generate
| claim | command | artifact |
|---|---|---|
| gate promotes / blocks / rolls back | `bash scripts/gate_e2e.sh` | `evidence/gate_e2e.txt` (also a CI artifact) |
| HPA scale-out, zero-downtime rollout, rollback, pod kill | Actions -> *Kubernetes e2e (kind)* or `bash scripts/k8s_e2e.sh` | `evidence/k8s/` |
| load profile and latency percentiles | `python scripts/loadtest.py --url ... --stages ...` | `loadtest.md` |

## Incident drill (fill in after you run it)
Run `scripts/loadtest.py` at a rate above one replica's capacity with the HPA disabled
(`--set autoscaling.enabled=false --set replicaCount=1`), watch `PlatformHighLatencyP95` fire, diagnose with the steps above, fix by enabling the HPA.
Write the real timeline and the dashboard screenshots here; do not describe an incident you did not run.

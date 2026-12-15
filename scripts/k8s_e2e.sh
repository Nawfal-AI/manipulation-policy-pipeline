#!/usr/bin/env bash
# Kubernetes end-to-end: two tenant namespaces, HPA scale-out under load, zero-downtime
# rolling update, rollback, and pod-kill recovery. Writes everything it observes to evidence/k8s/.
#
# Requires: docker, kind, kubectl, helm, python (with httpx, torch, numpy). Run from the repo root.
# The kind cluster name is taken from KIND_CLUSTER_NAME (default: kind):
#   kind create cluster --config k8s/kind/kind-config.yaml && bash scripts/k8s_e2e.sh
#
# Used by .github/workflows/k8s-e2e.yml, and runnable locally. Exits non-zero if the HPA never
# scales out or the rolling update drops requests.
set -euo pipefail
cd "$(dirname "$0")/.."
EV=evidence/k8s; mkdir -p "$EV"
CHART=k8s/helm/manipulation-policy
say() { echo "[k8s-e2e] $*"; }

say "building image and loading it into kind"
docker build -t policy-server:e2e . >/dev/null
kind load docker-image policy-server:e2e --name "${KIND_CLUSTER_NAME:-kind}"

say "creating a checkpoint to serve"
[ -f data/demos.npz ] || python generate_demos.py --num_episodes 200 >/dev/null
python scripts/ci_generate_checkpoint.py

say "installing metrics-server (HPA needs it)"
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml >/dev/null
kubectl -n kube-system patch deploy metrics-server --type=json \
  -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
kubectl -n kube-system rollout status deploy/metrics-server --timeout=180s

install_team() {  # name nodePort
  local team=$1 port=$2
  kubectl create namespace "team-$team" --dry-run=client -o yaml | kubectl apply -f -
  kubectl -n "team-$team" create configmap policy-checkpoint \
    --from-file=bc_policy.pt=checkpoints/bc_policy.pt --dry-run=client -o yaml | kubectl apply -f -
  helm upgrade --install "$team" "$CHART" -n "team-$team" \
    -f "$CHART/values-kind.yaml" -f "$CHART/values-team-$team.yaml" \
    --set service.type=NodePort --set service.nodePort="$port" \
    --set resources.requests.cpu=100m --set resources.limits.cpu=500m \
    --set autoscaling.targetCPUUtilizationPercentage=50 \
    --set image.repository=policy-server --set image.tag=e2e --set image.pullPolicy=Never \
    --set checkpoint.source=configMap --set checkpoint.configMapName=policy-checkpoint \
    --set autoscaling.minReplicas=1 --set networkPolicy.enabled=false --wait --timeout 180s
}
say "deploying two isolated tenants"
install_team robotics 30080
install_team vision 30081
{ kubectl get ns | grep team-; kubectl get resourcequota -A; kubectl get deploy,svc,hpa,pdb -A -l app.kubernetes.io/name=policy-server; } | tee "$EV/tenants.txt"

URL=http://localhost:30080/predict
curl -sf --retry 10 --retry-connrefused --retry-delay 2 "http://localhost:30080/ready" >/dev/null

say "load test with HPA timeline capture"
( while true; do date +%T; kubectl -n team-robotics get hpa,pods -o wide; echo; sleep 5; done ) > "$EV/hpa_timeline.txt" 2>&1 &
WATCH=$!
set +e
python scripts/loadtest.py --url "$URL" --stages 20:20,150:40,500:90,500:60,20:60 \
  --json-out "$EV/loadtest.json" --md-out "$EV/loadtest.md" --max-error-rate 0.02
LOAD_RC=$?
set -e
kill $WATCH 2>/dev/null || true
# `kubectl get hpa` columns: NAME REFERENCE TARGETS MINPODS MAXPODS REPLICAS AGE
MAXREP=$(grep -E '^horizontalpodautoscaler' "$EV/hpa_timeline.txt" | awk '{print $(NF-1)}' | sort -n | tail -1)
say "max HPA replicas observed: ${MAXREP:-unknown} (load test exit code $LOAD_RC)"
kubectl -n team-robotics describe hpa | tee "$EV/hpa_describe.txt" >/dev/null
kubectl -n team-robotics top pods 2>/dev/null | tee "$EV/top_pods.txt" || true

say "zero-downtime rolling update under light load"
python scripts/loadtest.py --url "$URL" --stages 40:50 --json-out "$EV/rolling_update.json" --max-error-rate 0.0 &
LT=$!
sleep 5
helm upgrade robotics "$CHART" -n team-robotics --reuse-values \
  --set 'extraEnv[0].name=RELEASE_MARKER' --set 'extraEnv[0].value=v2' --wait --timeout 180s
set +e; wait $LT; ROLL_RC=$?; set -e
helm history robotics -n team-robotics | tee "$EV/helm_history.txt"
say "rollback"
helm rollback robotics 1 -n team-robotics --wait --timeout 180s
helm history robotics -n team-robotics | tee -a "$EV/helm_history.txt"

say "pod kill during load"
python scripts/loadtest.py --url "$URL" --stages 60:40 --json-out "$EV/pod_kill.json" --max-error-rate 1.0 &
LT=$!
sleep 10
kubectl -n team-robotics get pods -l app=robotics-policy-server -o name | head -1 | xargs -r kubectl -n team-robotics delete --wait=false
wait $LT || true
kubectl -n team-robotics get pods | tee "$EV/pods_after_kill.txt"

say "result: scale-out=${MAXREP:-0} replicas, rolling-update exit=$ROLL_RC, load exit=$LOAD_RC"
[ "${MAXREP:-0}" -ge 2 ] || { say "FAIL: HPA never scaled above 1 replica"; exit 1; }
[ "$ROLL_RC" -eq 0 ] || { say "FAIL: requests failed during the rolling update"; exit 1; }
say "OK"

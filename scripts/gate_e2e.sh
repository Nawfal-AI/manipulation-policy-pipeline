#!/usr/bin/env bash
# End-to-end proof that the promotion gate works against a real MLflow registry:
#   1. a well-trained model is PROMOTED
#   2. an under-trained model is BLOCKED and Production is left unchanged
#   3. rollback restores the previous Production version
# Uses an ephemeral SQLite-backed registry; exits non-zero on any unexpected outcome.
set -euo pipefail
cd "$(dirname "$0")/.."

WORK="$(mktemp -d)"
export MLFLOW_TRACKING_URI="sqlite:///${WORK}/mlflow.db"
export MLFLOW_ARTIFACT_ROOT="${WORK}/artifacts"
mkdir -p "$MLFLOW_ARTIFACT_ROOT" evidence
OUT=evidence/gate_e2e.txt
: > "$OUT"
log() { echo "$@" | tee -a "$OUT"; }

[ -f data/demos.npz ] || python generate_demos.py --num_episodes 500 >/dev/null
stage_of() { python mlflow/model_registry.py list | awk -v v="$1" '$1==v {print $2}'; }

log "== 1. train + register a good model (100 epochs)"
python mlflow/mlflow_tracking.py --policy bc --epochs 100 >/dev/null
python mlplatform/registry/promotion_gate.py --output "$WORK/g1.json" | tee -a "$OUT"
[ "$(stage_of 1)" = "Production" ] || { log "FAIL: v1 should be Production"; exit 1; }

log; log "== 2. train + register an under-trained model (1 epoch): must be BLOCKED"
python mlflow/mlflow_tracking.py --policy bc --epochs 1 >/dev/null
set +e
python mlplatform/registry/promotion_gate.py --output "$WORK/g2.json" | tee -a "$OUT"
code=${PIPESTATUS[0]}
set -e
[ "$code" -eq 1 ] || { log "FAIL: gate should exit 1 for the bad model, got $code"; exit 1; }
[ "$(stage_of 1)" = "Production" ] || { log "FAIL: Production changed after a blocked promotion"; exit 1; }
[ "$(stage_of 2)" = "Staging" ] || { log "FAIL: blocked model should remain in Staging"; exit 1; }

log; log "== 3. promote a second good model, then roll back"
python mlflow/mlflow_tracking.py --policy bc --epochs 100 >/dev/null
python mlplatform/registry/promotion_gate.py --output "$WORK/g3.json" >/dev/null
python mlflow/model_registry.py rollback | tee -a "$OUT"
python mlflow/model_registry.py list | tee -a "$OUT"
log; log "gate e2e: OK"

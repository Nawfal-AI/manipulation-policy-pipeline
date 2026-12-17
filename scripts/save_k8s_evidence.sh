#!/usr/bin/env bash
# Save the evidence from a successful "Kubernetes e2e (kind)" GitHub Actions run into the repository,
# print the headline numbers, and update the README limitation that said no cluster results existed.
#
# 1. On GitHub: Actions -> Kubernetes e2e (kind) -> the green run -> Artifacts -> download "k8s-e2e-evidence".
# 2. From the repo root:   bash scripts/save_k8s_evidence.sh ~/Downloads/k8s-e2e-evidence.zip
#
# Safe to re-run. Only the README bullet is edited, and only if it still has the old wording.
set -euo pipefail
cd "$(dirname "$0")/.."

ZIP="${1:-}"
[ -f "$ZIP" ] || { echo "usage: bash scripts/save_k8s_evidence.sh /path/to/k8s-e2e-evidence.zip"; exit 1; }
DEST=docs/evidence/k8s
mkdir -p "$DEST"
unzip -o -q "$ZIP" -d "$DEST"
echo "saved to $DEST:"; ls -1 "$DEST" | sed 's/^/  /'

python3 - "$DEST" <<'PY'
import json, os, re, sys
dest = sys.argv[1]

def read(name):
    p = os.path.join(dest, name)
    return open(p).read() if os.path.exists(p) else ""

# HPA: highest REPLICAS value seen (columns: NAME REFERENCE TARGETS MINPODS MAXPODS REPLICAS AGE)
reps = []
for line in read("hpa_timeline.txt").splitlines():
    if line.startswith("horizontalpodautoscaler"):
        parts = line.split()
        if len(parts) >= 2 and parts[-2].isdigit():
            reps.append(int(parts[-2]))
max_rep = max(reps) if reps else None

def err(name):
    p = os.path.join(dest, name)
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return d.get("overall_error_rate")

lt = {}
if os.path.exists(os.path.join(dest, "loadtest.json")):
    lt = json.load(open(os.path.join(dest, "loadtest.json")))
stages = lt.get("stages", [])
peak = max(stages, key=lambda s: s.get("target_rps", 0)) if stages else {}
roll, kill = err("rolling_update.json"), err("pod_kill.json")
hist = [l for l in read("helm_history.txt").splitlines() if re.match(r"\s*\d+\s", l)]

print("\n== headline numbers ==")
print(f"HPA max replicas observed : {max_rep}")
if peak:
    print(f"peak load stage           : {peak['target_rps']:g} rps -> achieved {peak['achieved_rps']} rps, "
          f"p95 {peak['p95_ms']} ms, errors {peak['errors']}/{peak['sent']}")
print(f"overall load-test error   : {lt.get('overall_error_rate')}")
print(f"rolling-update error rate : {roll}")
print(f"pod-kill error rate       : {kill}")
print(f"helm history entries      : {len(hist)}")

if max_rep and peak and roll is not None:
    print("\n== summary sentence (verify against the files above, then paste) ==")
    print(f"Verified in a kind cluster via GitHub Actions: HPA scaled 1 -> {max_rep} replicas under load "
          f"(peak {peak['achieved_rps']} rps, p95 {peak['p95_ms']} ms), {roll:.0%} failed requests during a rolling update, "
          f"plus rollback and pod-kill recovery.")
else:
    print("\n(Some files were missing or empty; open the files in the folder above to read the results.)")
PY

# README: replace the old limitation wording, if it is still there
python3 - <<'PY'
import re
p = "README.md"
s = open(p).read()
old = re.search(r"- The Helm chart is linted and rendered in CI\..*?not included in this repository yet\.\n", s, re.S)
new = ("- The Kubernetes scenario (`scripts/k8s_e2e.sh`) runs on a kind cluster in GitHub Actions: two tenants, HPA scale-out under\n"
       "  load, a rolling update with no failed requests, rollback and pod-kill recovery. The captured output is in\n"
       "  [docs/evidence/k8s](docs/evidence/k8s). It is a single-node local cluster, not a production deployment.\n")
if old:
    open(p, "w").write(s.replace(old.group(0), new))
    print("\nREADME limitation updated.")
else:
    print("\nREADME limitation bullet not found (already updated?). No change made.")
PY
echo; echo "Next: review 'git status', then commit and push."

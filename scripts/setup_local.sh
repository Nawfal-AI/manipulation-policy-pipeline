#!/usr/bin/env bash
# One-shot local setup + verification (macOS Apple Silicon or Linux). Run from the repo root:
#   bash scripts/setup_local.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -d platform ]; then
  echo "ERROR: an old ./platform folder exists. It shadows Python's stdlib 'platform' module."
  echo "       Delete it:  rm -rf platform      (the code now lives in ./mlplatform)"
  exit 1
fi

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch          # default macOS wheel (CPU + Apple MPS); on Linux without a GPU add: --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt onnxscript

echo "== tests";          python -m pytest -q
echo "== lint";           ruff check .
echo "== gate scenario";  bash scripts/gate_e2e.sh
echo
echo "All good. Next: see README (benchmarks) or run the GitHub Actions workflows."

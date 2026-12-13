#!/usr/bin/env bash
# Produce the GPU evidence on a rented/borrowed GPU machine (Ubuntu + NVIDIA driver, 1-2 GPUs).
# A spot instance for an hour is enough. Results land in benchmarks/ and evidence/; commit them.
#
#   git clone <your repo> && cd manipulation-policy-pipeline && bash scripts/gpu_run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
nvidia-smi | tee evidence_nvidia_smi.txt

python3 -m venv .venv-gpu && source .venv-gpu/bin/activate
pip install -q --upgrade pip
pip install -q torch --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
pip install -q numpy scipy onnx onnxscript onnxruntime-gpu pandas
# Optional TensorRT execution provider row (skipped automatically if unavailable):
pip install -q tensorrt 2>/dev/null || echo "tensorrt wheel not installed; TensorRT row will be skipped"

python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.device_count(), 'GPU(s)')"

python generate_demos.py --num_episodes 500 >/dev/null
python scripts/ci_generate_checkpoint.py

echo "== inference benchmark (CPU / FP16 / ORT CPU / INT8 / CUDA EP / TensorRT EP)"
python benchmarks/hetero/hetero_benchmark.py --checkpoint checkpoints/bc_policy.pt

echo "== training progression, repo-sized and GPU-sized workloads (3 repeats, median)"
python benchmarks/training/run_matrix.py --workload small --repeats 3 --out-dir benchmarks/training/results_small
python benchmarks/training/run_matrix.py --workload large --repeats 3 --out-dir benchmarks/training/results_large

echo "Done. Review then commit: benchmarks/hetero/results.*, benchmarks/training/results_*/"

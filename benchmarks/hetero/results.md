# Heterogeneous Inference Benchmark

Benchmarks a BC policy checkpoint across three compute targets.
Results are generated and committed automatically by CI on every push to main.

**Model:** BC Policy (obs_dim=8, action_dim=2, hidden_dim=128)
**Targets:** CPU float32 · GPU FP16 (skipped in CI — no CUDA) · ONNX Runtime

> To regenerate locally:
> ```bash
> python benchmarks/hetero/hetero_benchmark.py \
>   --checkpoint checkpoints/bc_policy.pt \
>   --latency-budget-ms 10.0
> ```
> First regenerate the checkpoint if needed:
> ```bash
> python generate_demos.py
> python scripts/ci_generate_checkpoint.py
> ```

---

## Latest CI results (CPU — GitHub-hosted runner)

| Target | Batch | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (samples/s) |
|---|---|---|---|---|---|
| cpu_fp32 | 1 | ~0.015 | ~0.015 | ~0.016 | ~65,000 |
| gpu_fp16 | 1 | — | — | — | skipped: no CUDA device |
| onnx_runtime | 1 | — | — | — | see note |

> **Note on ONNX in CI:** ONNX Runtime requires `onnxscript` for export with PyTorch 2.x.
> When installed, results appear here automatically on the next push.
> GPU results require a self-hosted runner with a CUDA device.

## GPU results (Tesla T4, run locally)

See [benchmarks/results.md](../results.md) for full GPU benchmark results
from the original single-model inference benchmark on a Kaggle T4.
Key finding: **ONNX Runtime is 11x faster than baseline at batch size 1 on GPU.**

# Training throughput progression

Generated 2026-12-14 by `benchmarks/training/run_matrix.py`.

- **Hardware:** Tesla T4 x2 | CPU: x86_64 (4 logical cores)
- **Software:** torch 2.11.0+cu130, CUDA 13.0, Python 3.13.16
- **Workload:** `bc` policy, hidden-dim=2048, batch-size=4096, dataset-size=2000000, epochs=3, 1 warm-up epoch excluded
- **Repeats per row:** 3 (row shows the median)

Each row adds one change to the row above. `data wait` is the share of step time spent waiting for the next batch.

| step | change | samples/s | vs baseline | vs previous | step p50 (ms) | data wait | peak GPU mem (MB) |
|---|---|---|---|---|---|---|---|
| 1 baseline | fp32, DataLoader(num_workers=0), per-step host->device copy | 86,331 | 1.00x |  | 41.366 | 56% | 197.7 |
| 2 + data loading | num_workers=4, pin_memory, persistent_workers, prefetch | 137,651 | 1.59x | 1.59x | 28.709 | 6% | 197.7 |
| 3 + preloaded data | whole dataset resident on the device, no DataLoader | 140,042 | 1.62x | 1.02x | 29.04 | 0% | 291.7 |
| 4 + AMP (fp16) | torch.autocast fp16 + GradScaler | 586,620 | 6.80x | 4.19x | 6.965 | 2% | 255.0 |
| 5 + torch.compile | graph capture / kernel fusion | 579,838 | 6.72x | 0.99x | 7.056 | 2% | 255.8 |
| 6 DDP x2 GPUs | torchrun, NCCL, 2 processes, same per-GPU batch (scaling eff. 79%) | 921,589 | 10.68x |  | 8.882 | 1% | 192.1 |

## How to read this

- A row with *vs previous* close to 1.00x means that change did not help on this hardware and workload.
- High *data wait* means the run is input-bound: fix data loading before touching the model.
- DDP *scaling efficiency* = throughput / (fastest single-GPU row x N). Below ~85% usually means a
  communication or input bottleneck; very small models cannot hide all-reduce latency.
- Profiler traces for the baseline and the optimised run are in `profile_*.json` (open in
  https://ui.perfetto.dev) with operator tables in `profile_*.txt`.

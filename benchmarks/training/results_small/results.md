# Training throughput progression

Generated 2026-12-14 by `benchmarks/training/run_matrix.py`.

- **Hardware:** Tesla T4 x2 | CPU: x86_64 (4 logical cores)
- **Software:** torch 2.11.0+cu130, CUDA 13.0, Python 3.13.16
- **Workload:** `bc` policy, hidden-dim=256, batch-size=256, dataset-size=200000, epochs=3, 1 warm-up epoch excluded
- **Repeats per row:** 3 (row shows the median)

Each row adds one change to the row above. `data wait` is the share of step time spent waiting for the next batch.

| step | change | samples/s | vs baseline | vs previous | step p50 (ms) | data wait | peak GPU mem (MB) |
|---|---|---|---|---|---|---|---|
| 1 baseline | fp32, DataLoader(num_workers=0), per-step host->device copy | 87,504 | 1.00x |  | 2.909 | 48% | 19.1 |
| 2 + data loading | num_workers=4, pin_memory, persistent_workers, prefetch | 77,716 | 0.89x | 0.89x | 3.163 | 20% | 19.1 |
| 3 + preloaded data | whole dataset resident on the device, no DataLoader | 167,223 | 1.91x | 2.15x | 1.509 | 6% | 35.2 |
| 4 + AMP (fp16) | torch.autocast fp16 + GradScaler | 123,100 | 1.41x | 0.74x | 2.06 | 4% | 35.2 |
| 5 + torch.compile | graph capture / kernel fusion | 103,772 | 1.19x | 0.84x | 2.425 | 4% | 35.2 |
| 6 DDP x2 GPUs | torchrun, NCCL, 2 processes, same per-GPU batch (scaling eff. 49%) | 164,544 | 1.88x |  | 3.045 | 4% | 27.7 |

## How to read this

- A row with *vs previous* close to 1.00x means that change did not help on this hardware and workload.
- High *data wait* means the run is input-bound: fix data loading before touching the model.
- DDP *scaling efficiency* = throughput / (fastest single-GPU row x N). Below ~85% usually means a
  communication or input bottleneck; very small models cannot hide all-reduce latency.
- Profiler traces for the baseline and the optimised run are in `profile_*.json` (open in
  https://ui.perfetto.dev) with operator tables in `profile_*.txt`.

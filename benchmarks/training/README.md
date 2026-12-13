# Training performance study

`run_matrix.py` runs one optimisation at a time on top of the previous one and writes
`results.md` (+ `results.json`, Chrome traces `profile_*.json`, operator tables `profile_*.txt`):

| step | change | what it tests |
|---|---|---|
| 1 | baseline | fp32, `DataLoader(num_workers=0)` |
| 2 | data loading | workers, `pin_memory`, `persistent_workers`, prefetch |
| 3 | preloaded data | dataset resident on the device, no per-step host->device copy |
| 4 | mixed precision | `torch.autocast` bf16 (fp16 + `GradScaler` on GPUs without bf16, e.g. T4) |
| 5 | `torch.compile` | kernel fusion / graph capture |
| 6 | DDP | `torchrun` over 2, 4 GPUs; reports scaling efficiency |

Each result carries *data wait fraction* (share of a step spent waiting for the next batch): high
means input-bound, so tune loading before touching the model.

```bash
python benchmarks/training/run_matrix.py --quick                    # smoke test, seconds, CPU is fine
python benchmarks/training/run_matrix.py --workload small           # repo-sized MLP
python benchmarks/training/run_matrix.py --workload large --repeats 3   # big enough to load a GPU
torchrun --nproc_per_node=2 benchmarks/training/train_benchmark.py --name ddp2 --loader preloaded --amp bf16
```

**Read the workload before the numbers.** The repo's policy networks are tiny MLPs
(8 -> 256 -> 256 -> 2). On a modern GPU they are launch-bound, so AMP and `torch.compile` can show
~1.0x or even regress; that is a legitimate finding, not a bug. The `large` workload scales hidden
size and batch so the GPU is actually busy. Report both.

Results are only valid for the hardware printed at the top of each `results.md`. The files in this
directory are generated on the machine that ran the script; none are fabricated or extrapolated.
`scripts/gpu_run.sh` runs the whole study on a GPU box.

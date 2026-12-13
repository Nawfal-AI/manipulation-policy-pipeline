"""
Training-throughput benchmark with the knobs that matter for GPU efficiency.

One run = one configuration. ``run_matrix.py`` runs the optimisation progression
(baseline -> data loading -> mixed precision -> torch.compile -> multi-GPU DDP) and writes
``results.md`` with hardware metadata. Every run reports samples/s, step-time percentiles,
the fraction of each step spent *waiting for data* (the cheap way to tell a data-loader-bound
run from a compute-bound one) and peak GPU memory.

Single process:
    python benchmarks/training/train_benchmark.py --name baseline
    python benchmarks/training/train_benchmark.py --name amp --amp bf16 --loader preloaded
Multi-GPU (DDP, one process per GPU):
    torchrun --nproc_per_node=2 benchmarks/training/train_benchmark.py --name ddp2 --loader preloaded --amp bf16
Profile (writes a Chrome/Perfetto trace + an operator table):
    python benchmarks/training/train_benchmark.py --name profiled --profile

The workload is the repo's own policy networks on synthetic data of the same schema
(8-dim observation, 2-dim action). They are small, so a GPU is often *under-utilised* unless
--hidden-dim / --batch-size are scaled up; that is itself a finding the report makes visible.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from models import ACTION_DIM, OBS_DIM, BCPolicy, DiffusionPolicy  # noqa: E402


def hardware_info() -> Dict:
    info = {
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "gpu": None,
        "gpu_count": 0,
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
    return info


def synthetic_data(n: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(n, OBS_DIM, generator=g)
    actions = 0.05 * torch.tanh(obs[:, :ACTION_DIM] + 0.1 * torch.randn(n, ACTION_DIM, generator=g))
    return obs, actions


def build_model(policy: str, hidden: int):
    return BCPolicy(hidden_dim=hidden) if policy == "bc" else DiffusionPolicy(hidden_dim=hidden)


def loss_fn(policy: str, model, obs, act):
    if policy == "bc":
        return torch.nn.functional.mse_loss(model(obs), act)
    inner = model.module if isinstance(model, DDP) else model
    inner = getattr(inner, "_orig_mod", inner)
    return inner.training_loss(obs, act)


class Batches:
    """Yields (obs, act) already on the device. Two strategies: DataLoader or preloaded tensors."""

    def __init__(self, args, device, rank, world):
        obs, act = synthetic_data(args.dataset_size)
        self.device, self.args, self.epoch = device, args, 0
        self.preloaded = args.loader == "preloaded"
        if self.preloaded:
            # whole dataset lives on the device; batches are slices -> no host->device copy per step
            shard = slice(rank, None, world)
            self.obs, self.act = obs[shard].to(device), act[shard].to(device)
            self.n = len(self.obs)
        else:
            ds = TensorDataset(obs, act)
            self.sampler = DistributedSampler(ds, world, rank, shuffle=True) if world > 1 else None
            self.loader = DataLoader(
                ds,
                batch_size=args.batch_size,
                shuffle=self.sampler is None,
                sampler=self.sampler,
                num_workers=args.num_workers,
                pin_memory=args.pin_memory and device.type == "cuda",
                persistent_workers=args.persistent_workers and args.num_workers > 0,
                prefetch_factor=args.prefetch if args.num_workers > 0 else None,
                drop_last=True,
            )

    def steps_per_epoch(self) -> int:
        return self.n // self.args.batch_size if self.preloaded else len(self.loader)

    def epoch_iter(self):
        self.epoch += 1
        if self.preloaded:
            perm = torch.randperm(self.n, device=self.device)
            bs = self.args.batch_size
            for i in range(self.n // bs):
                idx = perm[i * bs:(i + 1) * bs]
                yield self.obs[idx], self.act[idx]
        else:
            if self.sampler is not None:
                self.sampler.set_epoch(self.epoch)
            non_block = self.args.pin_memory and self.device.type == "cuda"
            for o, a in self.loader:
                yield o.to(self.device, non_blocking=non_block), a.to(self.device, non_blocking=non_block)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def run(args) -> Dict:
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device("cuda", local_rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if use_cuda else "gloo")
    torch.manual_seed(0)

    model = build_model(args.policy, args.hidden_dim).to(device)
    if args.compile:
        model = torch.compile(model)
    if world > 1:
        model = DDP(model, device_ids=[local_rank] if use_cuda else None)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    amp_dtype = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}[args.amp]
    if amp_dtype is torch.float16 and not use_cuda:
        raise SystemExit("fp16 autocast is only supported on CUDA here; use --amp bf16 on CPU")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype is torch.float16 and use_cuda)
    batches = Batches(args, device, rank, world)

    def step(o, a):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss = loss_fn(args.policy, model, o, a)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        return loss

    step_ms, wait_ms, samples, timed_steps = [], [], 0, 0
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    profiler = None
    if args.profile and rank == 0:
        from torch.profiler import ProfilerActivity, profile, schedule

        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if use_cuda else [])
        profiler = profile(activities=acts, schedule=schedule(wait=2, warmup=3, active=10, repeat=1), record_shapes=True)
        profiler.__enter__()

    total_epochs = args.warmup_epochs + args.epochs
    for epoch in range(total_epochs):
        timed = epoch >= args.warmup_epochs
        it = batches.epoch_iter()
        sync(device)
        t_epoch = time.perf_counter()
        n_steps = 0
        while True:
            t0 = time.perf_counter()
            try:
                o, a = next(it)
            except StopIteration:
                break
            sync(device)
            t1 = time.perf_counter()
            step(o, a)
            sync(device)
            t2 = time.perf_counter()
            if profiler is not None:
                profiler.step()
            if timed:
                step_ms.append((t2 - t0) * 1000)
                wait_ms.append((t1 - t0) * 1000)
                samples += args.batch_size
                timed_steps += 1
            n_steps += 1
            if args.max_steps and n_steps >= args.max_steps:
                break
        if timed and args.epoch_log:
            print(f"[{args.name}] epoch {epoch - args.warmup_epochs + 1}: {n_steps} steps "
                  f"{(time.perf_counter() - t_epoch):.2f}s", flush=True)

    if profiler is not None:
        profiler.__exit__(None, None, None)
        os.makedirs(args.out_dir, exist_ok=True)
        trace = os.path.join(args.out_dir, f"profile_{args.name}.json")
        profiler.export_chrome_trace(trace)
        sort_key = "cuda_time_total" if use_cuda else "cpu_time_total"
        table = profiler.key_averages().table(sort_by=sort_key, row_limit=12)
        with open(os.path.join(args.out_dir, f"profile_{args.name}.txt"), "w") as f:
            f.write(table)

    total_s = sum(step_ms) / 1000
    result = {
        "name": args.name,
        "config": {k: v for k, v in vars(args).items() if k not in ("out_dir", "epoch_log")},
        "world_size": world,
        "device": device.type,
        # global throughput: every rank processes the same number of samples per timed step
        "samples_per_sec": round(world * samples / total_s, 1) if total_s else None,
        "step_ms_p50": round(float(np.percentile(step_ms, 50)), 3),
        "step_ms_p95": round(float(np.percentile(step_ms, 95)), 3),
        "data_wait_fraction": round(sum(wait_ms) / max(sum(step_ms), 1e-9), 3),
        "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if use_cuda else None,
        "timed_steps": timed_steps,
        "hardware": hardware_info(),
    }
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="run")
    p.add_argument("--policy", choices=["bc", "diffusion"], default="bc")
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--dataset-size", type=int, default=200_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=3, help="timed epochs")
    p.add_argument("--warmup-epochs", type=int, default=1, help="untimed (cudnn autotune, compile, caches)")
    p.add_argument("--max-steps", type=int, default=0, help="cap steps per epoch (smoke tests)")
    p.add_argument("--loader", choices=["dataloader", "preloaded"], default="dataloader")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--pin-memory", action="store_true")
    p.add_argument("--persistent-workers", action="store_true")
    p.add_argument("--prefetch", type=int, default=4)
    p.add_argument("--amp", choices=["none", "fp16", "bf16"], default="none")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is present")
    p.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
    p.add_argument("--out", default=None, help="write the result JSON here (rank 0)")
    p.add_argument("--epoch-log", action="store_true")
    return p


def main(argv: Optional[list] = None):
    args = parser().parse_args(argv)
    result = run(args)
    if int(os.environ.get("RANK", 0)) == 0:
        print(json.dumps({k: v for k, v in result.items() if k not in ("hardware", "config")}))
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w") as f:
                json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    main()

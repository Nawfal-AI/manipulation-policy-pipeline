"""
Run the training-optimisation progression and write ``results.md`` / ``results.json``.

Each row *adds one change* to the previous row, so the table shows what each change is worth
on the hardware it ran on. Rows that do not help are reported as such, not hidden.

    python benchmarks/training/run_matrix.py                       # repo-sized workload
    python benchmarks/training/run_matrix.py --workload large      # big enough to load a real GPU
    python benchmarks/training/run_matrix.py --repeats 3           # median of 3 runs per row
    python benchmarks/training/run_matrix.py --quick               # smoke test (seconds, CPU ok)

Multi-GPU rows run automatically when more than one GPU is visible.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import socket
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "train_benchmark.py")

WORKLOADS = {
    "small": {"hidden-dim": 256, "batch-size": 256, "dataset-size": 200_000},
    "large": {"hidden-dim": 2048, "batch-size": 4096, "dataset-size": 2_000_000},
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def amp_choice() -> str:
    if torch.cuda.is_available():
        # native bf16 needs compute capability >= 8.0 (Ampere+). Newer torch reports True on a T4 via
        # slow emulation, so decide from the hardware instead.
        return "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    return "bf16"


def run_once(name, flags, nproc, base, extra, out_dir):
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "r.json")
        argv = ["--name", name, "--out", out, "--out-dir", out_dir]
        for k, v in base.items():
            argv += [f"--{k}", str(v)]
        argv += flags + extra
        cmd = (
            [sys.executable, SCRIPT] + argv
            if nproc == 1
            else [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}",
                  f"--master_port={free_port()}", SCRIPT] + argv
        )
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not os.path.exists(out):
            return {"name": name, "error": (proc.stderr or proc.stdout)[-400:]}
        return json.load(open(out))


def median_run(runs):
    ok = [r for r in runs if "error" not in r]
    if not ok:
        return runs[0]
    ok.sort(key=lambda r: r["samples_per_sec"])
    best = ok[len(ok) // 2]
    best["samples_per_sec_all"] = [r["samples_per_sec"] for r in ok]
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workload", choices=WORKLOADS, default="small")
    p.add_argument("--policy", choices=["bc", "diffusion"], default="bc")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--quick", action="store_true")
    p.add_argument("--skip-compile", action="store_true")
    p.add_argument("--no-profile", action="store_true")
    p.add_argument("--out-dir", default=HERE)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    base = dict(WORKLOADS[args.workload])
    base["policy"] = args.policy
    base["epochs"] = args.epochs
    if args.quick:
        base.update({"dataset-size": 20_000, "epochs": 1})
    amp = amp_choice()
    gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

    steps = [
        ("1 baseline", "fp32, DataLoader(num_workers=0), per-step host->device copy", []),
        ("2 + data loading", f"num_workers={args.workers}, pin_memory, persistent_workers, prefetch",
         ["--num-workers", str(args.workers), "--pin-memory", "--persistent-workers"]),
        ("3 + preloaded data", "whole dataset resident on the device, no DataLoader", ["--loader", "preloaded"]),
        (f"4 + AMP ({amp})", f"torch.autocast {amp}" + (" + GradScaler" if amp == "fp16" else ""), ["--amp", amp]),
    ]
    if not args.skip_compile:
        steps.append(("5 + torch.compile", "graph capture / kernel fusion", ["--compile"]))

    results, cumulative = [], []
    good_flags, last_ok = [], None
    for name, desc, flags in steps:
        cumulative = cumulative + flags
        print(f"[matrix] {name} ...", flush=True)
        runs = [run_once(name, cumulative, 1, base, [], args.out_dir) for _ in range(args.repeats)]
        r = median_run(runs)
        r["description"] = desc
        results.append(r)
        if "error" not in r:
            good_flags, last_ok = list(cumulative), r
        print("   ", {k: r.get(k) for k in ("samples_per_sec", "step_ms_p50", "data_wait_fraction", "error")}, flush=True)

    ddp_rows = []
    if gpus >= 2 and last_ok is not None:
        # use the most optimised configuration that actually ran (e.g. without compile if it failed)
        cumulative = good_flags
        # efficiency is measured against the fastest single-GPU row, not just the last one
        single_best = max(r["samples_per_sec"] for r in results if "error" not in r)
        n = 2
        while n <= gpus:
            name = f"6 DDP x{n} GPUs"
            print(f"[matrix] {name} ...", flush=True)
            r = median_run([run_once(name, cumulative, n, base, [], args.out_dir) for _ in range(args.repeats)])
            r["description"] = f"torchrun, NCCL, {n} processes, same per-GPU batch"
            if "error" not in r:
                r["scaling_efficiency"] = round(r["samples_per_sec"] / (single_best * n), 3)
            ddp_rows.append(r)
            n *= 2
    results += ddp_rows

    if not args.no_profile and not args.quick:
        for name, flags in (("baseline", []), ("optimised", cumulative)):
            print(f"[matrix] profiling {name} ...", flush=True)
            run_once(f"profile-{name}", flags + ["--profile"], 1, {**base, "epochs": 1}, [], args.out_dir)

    hw = next((r["hardware"] for r in results if "hardware" in r), {})
    json.dump({"workload": base, "hardware": hw, "results": results}, open(os.path.join(args.out_dir, "results.json"), "w"), indent=2)
    write_markdown(os.path.join(args.out_dir, "results.md"), args, base, hw, results)
    print(f"[matrix] wrote {os.path.join(args.out_dir, 'results.md')}")


def write_markdown(path, args, base, hw, results):
    ok = [r for r in results if "error" not in r]
    ref = ok[0]["samples_per_sec"] if ok else None
    prev = None
    lines = [
        "# Training throughput progression",
        "",
        f"Generated {datetime.date.today().isoformat()} by `benchmarks/training/run_matrix.py`.",
        "",
        f"- **Hardware:** {hw.get('gpu') or 'no GPU (CPU run)'} x{hw.get('gpu_count', 0)} | CPU: {hw.get('cpu')} ({hw.get('cpu_count')} logical cores)",
        f"- **Software:** torch {hw.get('torch')}, CUDA {hw.get('cuda')}, Python {hw.get('python')}",
        f"- **Workload:** `{args.policy}` policy, {', '.join(f'{k}={v}' for k, v in base.items() if k != 'policy')}, 1 warm-up epoch excluded",
        f"- **Repeats per row:** {args.repeats} (row shows the median)",
        "",
        "Each row adds one change to the row above. `data wait` is the share of step time spent waiting for the next batch.",
        "",
        "| step | change | samples/s | vs baseline | vs previous | step p50 (ms) | data wait | peak GPU mem (MB) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['name']} | {r.get('description', '')} | failed | | | | | |")
            continue
        sps = r["samples_per_sec"]
        vs_ref = f"{sps / ref:.2f}x" if ref else ""
        vs_prev = f"{sps / prev:.2f}x" if prev and not r["name"].startswith("6") else ""
        mem = r["peak_gpu_mem_mb"] if r["peak_gpu_mem_mb"] is not None else "-"
        extra = f" (scaling eff. {r['scaling_efficiency']:.0%})" if "scaling_efficiency" in r else ""
        lines.append(
            f"| {r['name']} | {r['description']}{extra} | {sps:,.0f} | {vs_ref} | {vs_prev} | "
            f"{r['step_ms_p50']} | {r['data_wait_fraction']:.0%} | {mem} |"
        )
        if not r["name"].startswith("6"):
            prev = sps
    lines += [
        "",
        "## How to read this",
        "",
        "- A row with *vs previous* close to 1.00x means that change did not help on this hardware and workload.",
        "- High *data wait* means the run is input-bound: fix data loading before touching the model.",
        "- DDP *scaling efficiency* = throughput / (fastest single-GPU row x N). Below ~85% usually means a",
        "  communication or input bottleneck; very small models cannot hide all-reduce latency.",
        "- Profiler traces for the baseline and the optimised run are in `profile_*.json` (open in",
        "  https://ui.perfetto.dev) with operator tables in `profile_*.txt`.",
        "",
    ]
    open(path, "w").write("\n".join(lines))


if __name__ == "__main__":
    main()

"""
Heterogeneous Inference Benchmark Harness
==========================================
Benchmarks a registered model across three compute targets:
  1. CPU        — baseline float32
  2. GPU FP16   — half-precision on CUDA (skipped gracefully if no GPU)
  3. ONNX RT    — ONNX Runtime CPU and CUDA execution providers

This directly maps to the CERN requirement:
  "Identify, prototype and benchmark AI use cases across heterogeneous
   computing infrastructures."

The harness runs from CI (GitHub Actions) on every push to main,
commits the results as benchmarks/hetero/results.md, and fails the
build if p95 latency regresses beyond the configured budget.

Usage:
    # Benchmark a checkpoint directly
    python benchmarks/hetero/hetero_benchmark.py \\
        --checkpoint checkpoints/bc_policy.pt \\
        --latency-budget-ms 10.0

    # Benchmark the Production model from the registry
    python benchmarks/hetero/hetero_benchmark.py \\
        --model-name manipulation-policy-prod \\
        --latency-budget-ms 10.0

    # CI mode: fail build if any target exceeds budget
    python benchmarks/hetero/hetero_benchmark.py \\
        --checkpoint checkpoints/bc_policy.pt \\
        --ci
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from models import BCPolicy, DiffusionPolicy

WARMUP = 30
RUNS = 300
BATCH_SIZES = [1, 32, 256]
OUTPUT_DIR = os.path.dirname(__file__)
DEFAULT_LATENCY_BUDGET_MS = 10.0


# ── Model loading ──────────────────────────────────────────────────────────────

def _load_from_checkpoint(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device)
    policy_type = ckpt.get("policy_type", "bc")
    model = BCPolicy() if policy_type == "bc" else DiffusionPolicy()
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, policy_type


def _load_from_registry(model_name: str, device: str):
    from mlflow import MlflowClient
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    prod = [v for v in versions if v.current_stage == "Production"]
    if not prod:
        print(f"[hetero] No Production version for '{model_name}'. Using latest Staging.")
        prod = [v for v in versions if v.current_stage == "Staging"]
    if not prod:
        print(f"[hetero] No versions found for '{model_name}'.")
        sys.exit(1)
    latest = max(prod, key=lambda v: int(v.version))
    artifact_dir = client.download_artifacts(latest.run_id, "checkpoints")
    ckpt_files = [f for f in os.listdir(artifact_dir) if f.endswith(".pt")]
    return _load_from_checkpoint(os.path.join(artifact_dir, ckpt_files[0]), device)


# ── Benchmark targets ──────────────────────────────────────────────────────────

def _time_pytorch(model, batch, device, label: str) -> dict:
    batch = batch.to(device)
    with torch.no_grad():
        for _ in range(WARMUP):
            model(batch)
    if device == "cuda":
        torch.cuda.synchronize()

    latencies = []
    with torch.no_grad():
        for _ in range(RUNS):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(batch)
            if device == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)

    return _stats(label, batch.shape[0], latencies)


def _stats(label: str, batch_size: int, latencies: list) -> dict:
    arr = np.array(latencies)
    return {
        "target": label,
        "batch_size": batch_size,
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(float(arr.mean()), 4),
        "throughput_per_sec": int(batch_size / (arr.mean() / 1000)),
    }


def benchmark_cpu(model, batch_size: int) -> dict:
    """Target 1: CPU float32."""
    model_cpu = model.cpu().float()
    batch = torch.randn(batch_size, 8)
    return _time_pytorch(model_cpu, batch, "cpu", "cpu_fp32")


def benchmark_gpu_fp16(model, batch_size: int) -> dict:
    """Target 2: GPU FP16 (half-precision)."""
    if not torch.cuda.is_available():
        return {"target": "gpu_fp16", "batch_size": batch_size, "skipped": "no CUDA device"}
    device = "cuda"
    model_gpu = model.cuda().half()
    batch = torch.randn(batch_size, 8)
    result = _time_pytorch(model_gpu, batch.half(), device, "gpu_fp16")
    model.cpu().float()  # restore
    return result


def benchmark_onnx(model, batch_size: int, export_path: str) -> dict:
    """Target 3: ONNX Runtime (CPU + CUDA execution providers)."""
    try:
        import onnx
        import onnxruntime as ort
    except ImportError:
        return {
            "target": "onnx_runtime",
            "batch_size": batch_size,
            "skipped": "pip install onnx onnxruntime",
        }

    model_cpu = model.cpu().float()
    dummy = torch.randn(1, 8)
    os.makedirs(os.path.dirname(export_path), exist_ok=True)

    # torch.onnx.export requires onnxscript in torch>=2.0.
    # Catch any export failure gracefully so a missing optional
    # dependency does not fail the whole benchmark run.
    try:
        torch.onnx.export(
            model_cpu,
            dummy,
            export_path,
            input_names=["observation"],
            output_names=["action"],
            dynamic_axes={"observation": {0: "batch_size"}, "action": {0: "batch_size"}},
            opset_version=17,
        )
    except Exception as e:
        reason = type(e).__name__ + ": " + str(e).splitlines()[0][:120]
        print(f"  [onnx export failed] {reason}")
        return {
            "target": "onnx_runtime",
            "batch_size": batch_size,
            "skipped": f"export failed: {reason}",
        }

    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if torch.cuda.is_available()
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(export_path, providers=providers)
    input_name = sess.get_inputs()[0].name
    batch_np = np.random.randn(batch_size, 8).astype(np.float32)

    for _ in range(WARMUP):
        sess.run(None, {input_name: batch_np})
    latencies = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        sess.run(None, {input_name: batch_np})
        latencies.append((time.perf_counter() - t0) * 1000)

    result = _stats("onnx_runtime", batch_size, latencies)
    result["model_size_kb"] = os.path.getsize(export_path) // 1024
    result["execution_providers"] = providers
    return result


# ── Output formatting ──────────────────────────────────────────────────────────

def _write_markdown(all_results: list, device_info: dict, output_dir: str) -> str:
    gpu_name = device_info.get("gpu_name", "N/A")
    md_lines = [
        "# Heterogeneous Inference Benchmark",
        "",
        f"**CPU:** {device_info.get('cpu', 'unknown')}  ",
        f"**GPU:** {gpu_name}  ",
        "",
        "Targets: CPU float32 | GPU FP16 | ONNX Runtime",
        "",
    ]

    # Group by batch_size
    batch_sizes = sorted(set(r["batch_size"] for r in all_results if "skipped" not in r))
    for bs in batch_sizes:
        md_lines.append(f"## Batch size = {bs}")
        md_lines.append("")
        md_lines.append("| Target | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (samples/s) |")
        md_lines.append("|---|---|---|---|---|")
        for r in all_results:
            if r["batch_size"] != bs:
                continue
            if "skipped" in r:
                md_lines.append(f"| {r['target']} | — | — | — | {r['skipped']} |")
            else:
                md_lines.append(
                    f"| {r['target']} | {r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} | {r['throughput_per_sec']:,} |"
                )
        md_lines.append("")

    path = os.path.join(output_dir, "results.md")
    with open(path, "w") as f:
        f.write("\n".join(md_lines))
    return path


def _write_json(all_results: list, device_info: dict, output_dir: str) -> str:
    path = os.path.join(output_dir, "results.json")
    with open(path, "w") as f:
        json.dump({"device": device_info, "results": all_results}, f, indent=2)
    return path


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Heterogeneous inference benchmark")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", help="Path to a .pt checkpoint file")
    group.add_argument("--model-name", help="Registered model name in MLflow")
    parser.add_argument(
        "--latency-budget-ms",
        type=float,
        default=DEFAULT_LATENCY_BUDGET_MS,
        help="p95 latency budget for CI gate (batch_size=1)",
    )
    parser.add_argument(
        "--ci",
        action="store_true",
        help="Exit non-zero if any batch-1 target exceeds --latency-budget-ms",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    import platform as _platform
    device_info = {"cpu": _platform.processor(), "gpu_name": gpu_name, "device": device}

    print(f"[hetero] CPU: {device_info['cpu']}")
    print(f"[hetero] GPU: {gpu_name}")

    if args.checkpoint:
        model, policy_type = _load_from_checkpoint(args.checkpoint, device)
    else:
        model, policy_type = _load_from_registry(args.model_name, device)

    print(f"[hetero] Policy type: {policy_type}")

    onnx_export_path = os.path.join(OUTPUT_DIR, "model_export.onnx")
    all_results = []

    for bs in BATCH_SIZES:
        print(f"\n── Batch size {bs} ──")

        print("  [1/3] CPU float32 ...")
        r = benchmark_cpu(model, bs)
        all_results.append(r)
        if "skipped" not in r:
            print(f"       p50={r['p50_ms']}ms  p95={r['p95_ms']}ms  throughput={r['throughput_per_sec']:,}/s")

        print("  [2/3] GPU FP16 ...")
        r = benchmark_gpu_fp16(model, bs)
        all_results.append(r)
        if "skipped" not in r:
            print(f"       p50={r['p50_ms']}ms  p95={r['p95_ms']}ms  throughput={r['throughput_per_sec']:,}/s")
        else:
            print(f"       skipped: {r['skipped']}")

        print("  [3/3] ONNX Runtime ...")
        r = benchmark_onnx(model, bs, onnx_export_path)
        all_results.append(r)
        if "skipped" not in r:
            print(f"       p50={r['p50_ms']}ms  p95={r['p95_ms']}ms  throughput={r['throughput_per_sec']:,}/s")
        else:
            print(f"       skipped: {r['skipped']}")

    md_path = _write_markdown(all_results, device_info, OUTPUT_DIR)
    json_path = _write_json(all_results, device_info, OUTPUT_DIR)
    print(f"\n[hetero] Results → {md_path}")
    print(f"[hetero] JSON    → {json_path}")
    print("[hetero] Commit both files to GitHub to persist the benchmark history.")

    if args.ci:
        budget = args.latency_budget_ms
        violations = [
            r for r in all_results
            if r.get("batch_size") == 1
            and "skipped" not in r
            and r.get("p95_ms", 0) > budget
        ]
        if violations:
            for v in violations:
                print(f"[hetero] BUDGET EXCEEDED: {v['target']} p95={v['p95_ms']}ms > {budget}ms")
            sys.exit(1)
        else:
            print(f"[hetero] All batch-1 targets within {budget}ms p95 budget.")


if __name__ == "__main__":
    main()

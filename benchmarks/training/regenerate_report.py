"""
Rebuild results.md from an existing results.json (no re-run needed).

Recomputes DDP scaling efficiency against the FASTEST single-GPU row, which is the honest baseline
(older reports used the last row, which can be slower than an earlier one when an optimisation did
not help). Usage:

    python benchmarks/training/regenerate_report.py benchmarks/training/results_small benchmarks/training/results_large
"""
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_matrix import write_markdown  # noqa: E402


def regenerate(directory: str) -> None:
    path = os.path.join(directory, "results.json")
    data = json.load(open(path))
    results = data["results"]
    singles = [r["samples_per_sec"] for r in results if "error" not in r and r.get("world_size", 1) == 1]
    best = max(singles)
    for r in results:
        if "error" not in r and r.get("world_size", 1) > 1:
            r["scaling_efficiency"] = round(r["samples_per_sec"] / (best * r["world_size"]), 3)
    first = next(r for r in results if "error" not in r)
    args = SimpleNamespace(
        policy=first["config"]["policy"],
        repeats=len(first.get("samples_per_sec_all", [1])),
    )
    write_markdown(os.path.join(directory, "results.md"), args, data["workload"], data["hardware"], results)
    json.dump(data, open(path, "w"), indent=2)
    print(f"regenerated {directory}/results.md (fastest single-GPU row = {best:,.0f} samples/s)")


if __name__ == "__main__":
    for d in sys.argv[1:] or ["benchmarks/training/results_small", "benchmarks/training/results_large"]:
        regenerate(d)

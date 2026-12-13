"""
Open-loop HTTP load generator for the inference servers (no extra dependencies beyond httpx).

"Open loop" means requests are launched on a fixed schedule regardless of how fast earlier
ones finish, which is how real traffic behaves and avoids the coordinated-omission problem of
closed-loop tools (a slow server would otherwise *reduce* the offered load and hide itself).

Stages are "rps:seconds" pairs, e.g. a ramp that should trigger the HPA:

    python scripts/loadtest.py --url http://localhost:8000/predict --stages 20:15,100:30,300:60,20:30
    python scripts/loadtest.py --url http://localhost:8001/models/manipulation-policy-prod/predict \
        --stages 50:20,200:40 --json-out loadtest.json --md-out loadtest.md

Exit code is non-zero if the overall error rate exceeds --max-error-rate (default 1%), so it can
gate a CI job.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from typing import Dict, List

import httpx
import numpy as np

DEFAULT_PAYLOAD = {"observation": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}


def parse_stages(text: str):
    stages = []
    for part in text.split(","):
        rps, secs = part.split(":")
        stages.append((float(rps), float(secs)))
    return stages


async def run_stage(client: httpx.AsyncClient, url: str, payload: dict, rps: float, seconds: float, max_inflight: int):
    sem = asyncio.Semaphore(max_inflight)
    results: List[Dict] = []
    tasks = []

    async def one(scheduled: float):
        async with sem:
            try:
                r = await client.post(url, json=payload)
                ok = r.status_code == 200
                code = r.status_code
            except Exception:
                ok, code = False, 0
            t1 = time.perf_counter()
            # latency is measured from the *scheduled* send time so queueing delay counts
            results.append({"ok": ok, "code": code, "ms": (t1 - scheduled) * 1000})

    start = time.perf_counter()
    n = int(rps * seconds)
    for i in range(n):
        scheduled = start + i / rps
        delay = scheduled - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(one(scheduled)))
    await asyncio.gather(*tasks)
    elapsed = time.perf_counter() - start
    return results, elapsed


def summarise(results, elapsed, rps, seconds) -> Dict:
    ms = np.array([r["ms"] for r in results if r["ok"]]) if results else np.array([])
    errors = sum(1 for r in results if not r["ok"])
    pct = (lambda q: round(float(np.percentile(ms, q)), 2)) if len(ms) else (lambda q: None)
    return {
        "target_rps": rps,
        "seconds": seconds,
        "sent": len(results),
        "errors": errors,
        "error_rate": round(errors / max(len(results), 1), 4),
        "achieved_rps": round(len(results) / max(elapsed, 1e-9), 1),
        "p50_ms": pct(50),
        "p95_ms": pct(95),
        "p99_ms": pct(99),
    }


def to_markdown(url: str, rows: List[Dict]) -> str:
    out = [f"# Load test: `{url}`", "", "| target rps | duration (s) | sent | errors | achieved rps | p50 (ms) | p95 (ms) | p99 (ms) |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(
            f"| {r['target_rps']:g} | {r['seconds']:g} | {r['sent']} | {r['errors']} | {r['achieved_rps']} | "
            f"{r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} |"
        )
    return "\n".join(out) + "\n"


async def main_async(args) -> int:
    payload = json.loads(args.payload) if args.payload else DEFAULT_PAYLOAD
    limits = httpx.Limits(max_connections=args.max_inflight, max_keepalive_connections=args.max_inflight)
    rows = []
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as client:
        # warm-up so model load time does not pollute the first stage
        for _ in range(3):
            try:
                await client.post(args.url, json=payload)
            except Exception:
                pass
        for rps, secs in parse_stages(args.stages):
            print(f"[load] stage: {rps:g} rps for {secs:g}s", flush=True)
            results, elapsed = await run_stage(client, args.url, payload, rps, secs, args.max_inflight)
            row = summarise(results, elapsed, rps, secs)
            rows.append(row)
            print(f"[load]   -> {row}", flush=True)

    total_sent = sum(r["sent"] for r in rows)
    total_err = sum(r["errors"] for r in rows)
    rate = total_err / max(total_sent, 1)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"url": args.url, "stages": rows, "overall_error_rate": rate}, f, indent=2)
    if args.md_out:
        with open(args.md_out, "w") as f:
            f.write(to_markdown(args.url, rows))
    print(f"[load] overall error rate {rate:.2%} ({total_err}/{total_sent})")
    return 0 if rate <= args.max_error_rate else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--stages", default="20:10,100:20,20:10", help="comma list of rps:seconds")
    p.add_argument("--payload", default=None, help="JSON request body (default: a valid 8-dim observation)")
    p.add_argument("--max-inflight", type=int, default=256)
    p.add_argument("--timeout", type=float, default=5.0)
    p.add_argument("--max-error-rate", type=float, default=0.01)
    p.add_argument("--json-out", default=None)
    p.add_argument("--md-out", default=None)
    sys.exit(asyncio.run(main_async(p.parse_args())))


if __name__ == "__main__":
    main()

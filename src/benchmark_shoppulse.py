"""
Phase 7 — Repeatable Live ShopPulse HTTP Benchmark Harness
=========================================================
Runs matched concurrent HTTP benchmarks against ShopPulse (http://127.0.0.1:8501)
for both Predictive and Reactive policies in alternating order across
concurrency levels [10, 24, 25, 50] with 3 repetitions each.

Outputs:
  outputs/live_http_requests.csv
  outputs/live_benchmark_summary.csv
  outputs/live_benchmark_comparison.png
  outputs/live_benchmark_comparison.svg
"""

from __future__ import annotations

import concurrent.futures
import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

BASE_URL = "http://127.0.0.1:8501"
CONCURRENCY_LEVELS = [10, 24, 25, 50]
REPS = 3


def server_alive() -> bool:
    try:
        urllib.request.urlopen(f"{BASE_URL}/api/telemetry", timeout=2).read()
        return True
    except Exception:
        return False


def post_json(path: str, obj: dict, timeout: int = 20) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(obj).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(path: str, timeout: int = 10) -> dict:
    with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def one_request(i: int, policy: str, conc: int, rep: int) -> dict:
    ts = datetime.now(timezone.utc).isoformat()
    fn = "checkout" if i % 4 == 0 else ("search" if i % 2 == 0 else "catalog")
    t0 = time.perf_counter()
    status = 0
    cold = False
    sla_v = False
    ok = False
    try:
        if fn == "checkout":
            d = post_json("/api/checkout", {"items": [{"price": 199.0, "qty": 1}]}, timeout=25)
        elif fn == "search":
            d = get_json("/api/search?q=Laptop", timeout=25)
        else:
            d = get_json("/api/catalog?category=All", timeout=25)
        status = 200
        ok = True
        cold = bool(d.get("cold_start", False))
        sla_v = bool(d.get("sla_violated", False))
    except Exception:
        status = 500
        ok = False
        sla_v = True
    lat_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "timestamp_utc": ts,
        "policy": policy,
        "concurrency": conc,
        "repetition": rep,
        "request_idx": i,
        "endpoint": fn,
        "http_status": status,
        "success": ok,
        "client_latency_ms": round(lat_ms, 2),
        "cold_start": cold,
        "sla_violated_server": sla_v,
        "sla_violated_client_300ms": lat_ms > 300.0,
    }


def main():
    started_proc = None
    if not server_alive():
        print("[INFO] Starting local ShopPulse server on 127.0.0.1:8501...")
        started_proc = subprocess.Popen(
            [sys.executable, str(ROOT / "src" / "ecommerce_app" / "server.py"), "8501"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        t0 = time.time()
        while time.time() - t0 < 30:
            if server_alive():
                break
            time.sleep(1.0)
        if not server_alive():
            raise RuntimeError("Could not start ShopPulse server on 127.0.0.1:8501")

    req_rows = []
    try:
        for conc in CONCURRENCY_LEVELS:
            for rep in range(1, REPS + 1):
                # Alternating order to avoid ordering bias
                order = ("predictive", "reactive") if rep % 2 == 1 else ("reactive", "predictive")
                for policy in order:
                    post_json("/api/control/mode", {"mode": policy})
                    time.sleep(0.4)
                    if policy == "predictive":
                        # Trigger forecast-driven pre-warming before burst
                        try:
                            post_json("/api/control/prewarm_forecast", {"expected_rps": float(conc)}, timeout=20)
                        except Exception:
                            pass

                    t_batch = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(conc, 32)) as pool:
                        batch_res = list(pool.map(lambda idx: one_request(idx, policy, conc, rep), range(conc)))
                    batch_s = time.perf_counter() - t_batch
                    tel = get_json("/api/telemetry")
                    for r in batch_res:
                        r["batch_throughput_rps"] = round(conc / max(batch_s, 0.001), 2)
                        r["warm_containers_after"] = tel["warm_containers"]
                        r["energy_proxy_after"] = tel["energy_proxy"]
                    req_rows.extend(batch_res)
                    mean_l = np.mean([r["client_latency_ms"] for r in batch_res])
                    colds = sum(1 for r in batch_res if r["cold_start"])
                    print(f"  conc={conc:2d} rep={rep} policy={policy:10s} -> mean_lat={mean_l:6.1f}ms, cold={colds:2d}, warm_after={tel['warm_containers']}")
    finally:
        if started_proc is not None:
            started_proc.terminate()
            try:
                started_proc.wait(timeout=5)
            except Exception:
                started_proc.kill()

    df_req = pd.DataFrame(req_rows)
    df_req.to_csv(OUT / "live_http_requests.csv", index=False)

    summary = df_req.groupby(["policy", "concurrency"], as_index=False).agg(
        total_requests=("client_latency_ms", "count"),
        success_rate_pct=("success", lambda s: round(float(s.mean()) * 100.0, 2)),
        mean_latency_ms=("client_latency_ms", lambda s: round(float(s.mean()), 2)),
        median_latency_ms=("client_latency_ms", lambda s: round(float(s.median()), 2)),
        p95_latency_ms=("client_latency_ms", lambda s: round(float(np.percentile(s, 95)), 2)),
        p99_latency_ms=("client_latency_ms", lambda s: round(float(np.percentile(s, 99)), 2)),
        std_latency_ms=("client_latency_ms", lambda s: round(float(s.std(ddof=1)), 2)),
        total_cold_starts=("cold_start", "sum"),
        cold_start_rate_pct=("cold_start", lambda s: round(float(s.mean()) * 100.0, 2)),
        sla_violations=("sla_violated_client_300ms", "sum"),
        sla_violation_rate_pct=("sla_violated_client_300ms", lambda s: round(float(s.mean()) * 100.0, 2)),
        mean_throughput_rps=("batch_throughput_rps", lambda s: round(float(s.mean()), 2)),
        mean_warm_containers=("warm_containers_after", lambda s: round(float(s.mean()), 2)),
        mean_energy_proxy=("energy_proxy_after", lambda s: round(float(s.mean()), 3)),
    )
    summary.to_csv(OUT / "live_benchmark_summary.csv", index=False)
    print("\n=== LIVE SHOPPULSE BENCHMARK SUMMARY ===")
    print(summary.to_string(index=False))

    # Plot Predictive vs Reactive across concurrency levels
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle(
        "Live ShopPulse HTTP Benchmark — Predictive Pre-Warming vs. Reactive Scaling\n"
        "(Real OS worker subprocesses, 3 alternating repetitions per concurrency level)",
        fontsize=11, fontweight="bold",
    )
    for pol, color, marker in [("predictive", "#10b981", "o"), ("reactive", "#ef4444", "s")]:
        sub = summary[summary["policy"] == pol].sort_values("concurrency")
        axes[0].plot(sub["concurrency"], sub["mean_latency_ms"], marker=marker, color=color, linewidth=2, label=pol.title())
        axes[1].plot(sub["concurrency"], sub["cold_start_rate_pct"], marker=marker, color=color, linewidth=2, label=pol.title())
        axes[2].plot(sub["concurrency"], sub["sla_violation_rate_pct"], marker=marker, color=color, linewidth=2, label=pol.title())

    axes[0].axhline(300.0, color="gray", linestyle="--", linewidth=0.9, label="SLA (300 ms)")
    axes[0].set_title("Mean Client Latency (ms)")
    axes[1].set_title("Cold-Start Rate (%)")
    axes[2].set_title("SLA Violation Rate (>300ms, %)")
    for ax in axes:
        ax.set_xlabel("Concurrent Requests")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT / "live_benchmark_comparison.png", dpi=150, bbox_inches="tight")
    plt.savefig(OUT / "live_benchmark_comparison.svg", bbox_inches="tight")
    plt.close()
    print("[OK] Saved live_http_requests.csv, live_benchmark_summary.csv, and live_benchmark_comparison.png/svg")


if __name__ == "__main__":
    main()

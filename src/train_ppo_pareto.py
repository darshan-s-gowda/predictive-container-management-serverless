"""
Phase 3 — PPO Latency–Energy Pareto Exploration
==============================================
Preserves outputs/ppo_container_controller_calibrated.zip untouched.
Trains an energy-aware PPO variant (higher W_EN=0.8, W_WASTE=0.25) strictly
on the Azure training segment (time_idx 0–3426), saves:
  outputs/ppo_container_controller_energy_aware.zip
  outputs/ppo_pareto_comparison.csv
  outputs/ppo_pareto_comparison.png
  outputs/ppo_pareto_comparison.svg
"""

from __future__ import annotations

import sys
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ppo_calibrated_env import (
    ACTION_MAP,
    build_persistence_forecast,
    build_ppo_observation,
    build_training_episodes,
    load_azure_concurrency,
    CalibratedServerlessEnv,
)
from serverless_simulator import ServerlessSimulator

OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
ORIG_PPO = OUT / "ppo_container_controller_calibrated.zip"
ENERGY_PPO = OUT / "ppo_container_controller_energy_aware.zip"
SEEDS = list(range(42, 52))


def eval_ppo_model(name: str, model, actual_conc: np.ndarray, fcst_conc: np.ndarray) -> list[dict]:
    rows = []
    for seed in SEEDS:
        sim = ServerlessSimulator(sla_ms=200.0, initial_warm=4, seed=seed)

        def pfn(obs: dict) -> str:
            vec = build_ppo_observation(
                prev_load=float(obs["actual_invocations"]),
                next_forecast=float(obs["predicted_invocations"]),
                warm=int(obs["warm_containers"]),
                latency=float(obs["latency_ms"]),
                energy=float(obs["energy_proxy"]),
                cold_proxy=float(obs.get("cold_start_proxy", 0.0)),
                step_idx=int(obs.get("time_idx", 0)),
                episode_len=int(obs.get("episode_len", len(actual_conc))),
                steps_since_scale=int(obs.get("steps_since_scale", 0)),
                sla_ms=200.0,
                max_containers=50,
            )
            a_int, _ = model.predict(vec, deterministic=True)
            return ACTION_MAP[int(a_int)]

        hist = sim.run(actual_conc, fcst_conc, pfn)
        df = pd.DataFrame([asdict(m) for m in hist])
        rows.append({
            "model": name,
            "seed": seed,
            "mean_latency_ms": float(df["latency_ms"].mean()),
            "sla_viol_rate": float(df["sla_violation"].mean()),
            "avg_warm": float(df["warm_containers"].mean()),
            "avg_energy_proxy": float(df["energy_proxy"].mean()),
            "scaling_actions": int((~df["action"].isin(["NO_OP", "REUSE"])).sum()),
        })
    return rows


def main():
    from stable_baselines3 import PPO

    data_csv = ROOT / "data" / "azure_serverless_workload.csv"
    train_conc, test_conc, _ = load_azure_concurrency(data_csv)
    rng = np.random.default_rng(42)
    episodes = build_training_episodes(train_conc, episode_len=288, n_synthetic_variations=3, rng=rng)

    energy_weights = {
        "W_SLA": 5.0,
        "W_LAT": 0.4,
        "W_EN": 0.8,
        "W_COLD": 0.3,
        "W_WASTE": 0.25,
        "W_OSC": 0.15,
    }
    env = CalibratedServerlessEnv(episodes=episodes, sla_ms=200.0, seed=42, reward_weights=energy_weights)
    model_ea = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=0,
        seed=42,
    )

    t0 = time.perf_counter()
    print("[INFO] Training Energy-Aware PPO (150,000 timesteps on train segment only)...")
    model_ea.learn(total_timesteps=150_000)
    elapsed_s = time.perf_counter() - t0
    model_ea.save(str(ENERGY_PPO))
    print(f"[OK] Saved {ENERGY_PPO} in {elapsed_s:.1f}s")

    model_orig = PPO.load(str(ORIG_PPO))
    test_fcst = build_persistence_forecast(test_conc)

    all_rows = []
    all_rows.extend(eval_ppo_model("PPO (Original Calibrated)", model_orig, test_conc, test_fcst))
    all_rows.extend(eval_ppo_model("PPO (Energy-Aware)", model_ea, test_conc, test_fcst))

    df_all = pd.DataFrame(all_rows)
    summary = df_all.groupby("model", as_index=False).agg(
        mean_latency_ms=("mean_latency_ms", "mean"),
        std_latency_ms=("mean_latency_ms", "std"),
        sla_viol_rate=("sla_viol_rate", "mean"),
        avg_warm=("avg_warm", "mean"),
        avg_energy_proxy=("avg_energy_proxy", "mean"),
        std_energy_proxy=("avg_energy_proxy", "std"),
        scaling_actions=("scaling_actions", "mean"),
    )
    summary["train_seconds"] = [0.0, round(elapsed_s, 1)]
    summary.to_csv(OUT / "ppo_pareto_comparison.csv", index=False)

    print("\n=== PPO PARETO COMPARISON (605 Holdout Buckets, 10 Seeds, SIMULATED) ===")
    print(summary.to_string(index=False))

    # Plot Pareto scatter with end_to_end_summary baselines
    e2e_path = OUT / "end_to_end_summary.csv"
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    if e2e_path.exists():
        e2e = pd.read_csv(e2e_path)
        for _, r in e2e.iterrows():
            ax.scatter(r["avg_energy_proxy_mean"], r["mean_latency_ms_mean"], s=90, alpha=0.8, label=r["policy"])
            ax.annotate(r["policy"], (r["avg_energy_proxy_mean"], r["mean_latency_ms_mean"]),
                        textcoords="offset points", xytext=(5, 4), fontsize=7.5)

    ea_row = summary[summary["model"] == "PPO (Energy-Aware)"].iloc[0]
    ax.scatter(ea_row["avg_energy_proxy"], ea_row["mean_latency_ms"], s=140, marker="*", color="red",
               label="PPO (Energy-Aware)", zorder=6)
    ax.annotate("PPO (Energy-Aware)", (ea_row["avg_energy_proxy"], ea_row["mean_latency_ms"]),
                textcoords="offset points", xytext=(6, -10), fontsize=8, fontweight="bold", color="red")

    ax.axhline(200.0, color="gray", linestyle="--", linewidth=0.9, label="SLA Target (200 ms)")
    ax.set_xlabel("Mean Energy Proxy (lower = more efficient)")
    ax.set_ylabel("Mean Simulated Latency (ms, lower = faster)")
    ax.set_title("Latency–Energy Pareto Trade-off (605 Holdout Buckets, 10 Seeds, SIMULATED)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "ppo_pareto_comparison.png", dpi=150, bbox_inches="tight")
    plt.savefig(OUT / "ppo_pareto_comparison.svg", bbox_inches="tight")
    plt.close()
    print("[OK] Saved outputs/ppo_pareto_comparison.csv and PNG/SVG")


if __name__ == "__main__":
    main()

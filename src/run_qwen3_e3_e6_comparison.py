"""
Phase 4.2 — Live Qwen3 (qwen3:0.6b) vs. LocalRuleProvider E3/E6 Comparison
==========================================================================
Runs E3 (Log-TFT + Planner + SafetyShield) and E6 (Log-TFT + Planner + PPO + SafetyShield)
over a 30-bucket high-activity window of the Azure chronological holdout
(starting at peak segment time_idx 3715..3744) using BOTH:
  - LocalRuleProvider
  - Live OllamaProvider(qwen3:0.6b)

Outputs:
  outputs/qwen3_vs_local_ablation.csv
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from end_to_end_evaluation import (
    BUCKET_SECONDS,
    LOG_TFT_PATH,
    SLA_MS,
    load_aligned_prediction,
    load_azure_workload,
    reactive_rule_action,
)
from planner_providers import LocalRuleProvider, OllamaProvider
from ppo_calibrated_env import ACTION_MAP, build_ppo_observation
from safety_shield import SafetyShield
from serverless_simulator import CAPACITY_PER_CONTAINER, ServerlessSimulator

OUT = ROOT / "outputs"
PPO_MODEL_PATH = OUT / "ppo_container_controller_calibrated.zip"

SYSTEM_PROMPT = (
    "You are a serverless container management planner. "
    "Return ONLY valid JSON with keys: recommended_action, rationale, confidence, "
    "container_delta, expected_latency_ms, sla_risk. "
    "Allowed recommended_action: NO_OP, PREWARM, SCALE_OUT, SCALE_IN, REUSE, TERMINATE_IDLE. "
    "confidence MUST be a decimal float in [0.0, 1.0]. "
    "Allowed sla_risk: low, medium, high. container_delta integer in [-10, 10]. "
    "Example: {\"recommended_action\":\"PREWARM\",\"rationale\":\"forecast rising\",\"confidence\":0.85,\"container_delta\":1,\"expected_latency_ms\":120.0,\"sla_risk\":\"medium\"}."
)


def main():
    from stable_baselines3 import PPO

    df_full = load_azure_workload()
    split = int(len(df_full) * 0.85)
    train_df = df_full.iloc[:split].copy()
    test_df = df_full.iloc[split:].reset_index(drop=True)
    train_mean_dur = float(train_df["mean_duration_seconds"].mean())

    tft_inv = load_aligned_prediction(test_df, LOG_TFT_PATH, "log_tft_predicted_invocations")
    actual_all = test_df["invocation_count"].to_numpy(dtype=np.float64) * test_df["mean_duration_seconds"].to_numpy(dtype=np.float64) / BUCKET_SECONDS
    fcst_all = tft_inv * train_mean_dur / BUCKET_SECONDS

    # 30-bucket active burst window inside holdout (indices 290..320)
    actual_win = actual_all[290:320]
    fcst_win = fcst_all[290:320]

    ppo_model = PPO.load(str(PPO_MODEL_PATH))
    fallback = LocalRuleProvider()
    qwen = OllamaProvider(endpoint="http://localhost:11434", model="qwen3:0.6b", timeout=60)

    rows = []
    for cfg_name, prov, use_ppo in [
        ("E3_LocalRule", fallback, False),
        ("E3_Qwen3_0.6b", qwen, False),
        ("E6_LocalRule", fallback, True),
        ("E6_Qwen3_0.6b", qwen, True),
    ]:
        sim = ServerlessSimulator(sla_ms=SLA_MS, initial_warm=4, seed=42)
        shield = SafetyShield(min_containers=1, max_containers=50, cooldown_steps=1)
        calls, fallbacks, shield_ov, lat_sum_ms = 0, 0, 0, 0.0

        def policy_fn(obs: dict) -> str:
            nonlocal calls, fallbacks, shield_ov, lat_sum_ms
            calls += 1
            up = "\n".join([
                f"forecast_invocations={obs['predicted_invocations'] * CAPACITY_PER_CONTAINER:.2f}",
                f"current_capacity={obs['warm_containers'] * CAPACITY_PER_CONTAINER:.1f}",
                f"current_latency_ms={obs['latency_ms']:.1f}",
                f"sla_ms={obs['sla_ms']:.1f}",
                f"warm_containers={obs['warm_containers']}",
                f"cold_start_rate={obs.get('cold_start_proxy', 0.0):.4f}",
                f"capacity_limit=50",
            ])
            t0 = time.perf_counter()
            res = prov.call(SYSTEM_PROMPT, up)
            lat_sum_ms += (time.perf_counter() - t0) * 1000.0
            if res.fallback_used or res.plan_dict is None:
                fallbacks += 1
                pdict = fallback.call(SYSTEM_PROMPT, up).plan_dict
            else:
                pdict = res.plan_dict

            plan_act = pdict["recommended_action"]
            plan_risk = pdict.get("sla_risk", "low")

            if use_ppo:
                vec = build_ppo_observation(
                    prev_load=float(obs["actual_invocations"]),
                    next_forecast=float(obs["predicted_invocations"]),
                    warm=int(obs["warm_containers"]),
                    latency=float(obs["latency_ms"]),
                    energy=float(obs["energy_proxy"]),
                    cold_proxy=float(obs.get("cold_start_proxy", 0.0)),
                    step_idx=int(obs.get("time_idx", 0)),
                    episode_len=len(actual_win),
                    steps_since_scale=int(obs.get("steps_since_scale", 0)),
                    sla_ms=float(obs.get("sla_ms", SLA_MS)),
                    max_containers=50,
                )
                a_int, _ = ppo_model.predict(vec, deterministic=True)
                ppo_act = ACTION_MAP[int(a_int)]
                cand = plan_act if (plan_act in ("PREWARM", "SCALE_OUT") and plan_risk == "high" and ppo_act in ("NO_OP", "REUSE")) else ppo_act
            else:
                cand = plan_act

            sres = shield.validate(cand, {
                "warm_containers": obs["warm_containers"],
                "latency_ms": obs["latency_ms"],
                "sla_target_ms": obs["sla_ms"],
                "step": obs["time_idx"],
            })
            if sres.was_overridden:
                shield_ov += 1
            return sres.approved_action

        hist = sim.run(actual_win, fcst_win, policy_fn)
        df = pd.DataFrame([asdict(m) for m in hist])
        row = {
            "config": cfg_name,
            "planner_model": prov.model_id,
            "steps": len(df),
            "mean_sim_latency_ms": round(float(df["latency_ms"].mean()), 2),
            "sla_viol_rate_pct": round(float(df["sla_violation"].mean()) * 100.0, 2),
            "mean_warm_containers": round(float(df["warm_containers"].mean()), 2),
            "mean_energy_proxy": round(float(df["energy_proxy"].mean()), 3),
            "planner_calls": calls,
            "fallback_rate_pct": round(fallbacks / max(calls, 1) * 100.0, 1),
            "shield_overrides": shield_ov,
            "mean_planner_ms": round(lat_sum_ms / max(calls, 1), 1),
        }
        rows.append(row)
        print(f"  {cfg_name:15s}: sim_lat={row['mean_sim_latency_ms']:6.1f}ms | SLA={row['sla_viol_rate_pct']:5.1f}% | "
              f"warm={row['mean_warm_containers']:4.2f} | energy={row['mean_energy_proxy']:5.3f} | "
              f"shield_ov={shield_ov:2d} | fb={row['fallback_rate_pct']:4.1f}% | pl_ms={row['mean_planner_ms']:6.1f}")

    pd.DataFrame(rows).to_csv(OUT / "qwen3_vs_local_ablation.csv", index=False)
    print("[OK] Saved outputs/qwen3_vs_local_ablation.csv")


if __name__ == "__main__":
    main()

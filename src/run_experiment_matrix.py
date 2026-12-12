"""
Phase 1 / Phase 4 / Phase 6 — Unified Ablation Matrix (E0–E6)
=============================================================
Runs all 7 ablation configurations on the exact same chronological Azure
holdout segment (time_idx 3427–4031, 605 buckets) and exact same
ServerlessSimulator physics (CAPACITY_PER_CONTAINER=10, SLA_MS=200.0) as
end_to_end_evaluation.py, across 10 seeds (42–51).

Configurations:
  E0: Constant-mean forecast (train mean), Rules,          Rules,  SafetyShield
  E1: Persistence forecast,                Rules,          Rules,  SafetyShield
  E2: TFT forecast,                        Rules,          Rules,  SafetyShield
  E3: TFT forecast,                        Planner(local), Rules,  SafetyShield
  E4: Persistence forecast,                Rules,          PPO,    SafetyShield
  E5: TFT forecast,                        Rules,          PPO,    SafetyShield
  E6: TFT forecast,                        Planner(local), PPO,    SafetyShield

Outputs:
  outputs/experiment_matrix_results.csv
  outputs/experiment_matrix_per_seed.csv
  outputs/experiment_matrix_comparison.png
  outputs/experiment_matrix_comparison.svg

All reported metrics are SIMULATED PROXIES from Azure trace concurrency.
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from end_to_end_evaluation import (
    BUCKET_SECONDS,
    LOG_TFT_PATH,
    ORIGINAL_TFT_PATH,
    SLA_MS,
    build_azure_test,
    load_aligned_prediction,
    load_azure_workload,
    reactive_rule_action,
)


def to_concurrency(invocations, duration_seconds):
    return np.asarray(invocations, dtype=np.float64) * np.asarray(duration_seconds, dtype=np.float64) / BUCKET_SECONDS
from planner_providers import build_provider_from_env, LocalRuleProvider
from ppo_calibrated_env import ACTION_MAP, build_ppo_observation
from safety_shield import SafetyShield
from serverless_simulator import CAPACITY_PER_CONTAINER, ServerlessSimulator

OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
PPO_MODEL_PATH = OUT / "ppo_container_controller_calibrated.zip"
SEEDS = list(range(42, 52))  # 10 reproducible seeds


def load_ppo():
    if not PPO_MODEL_PATH.exists():
        return None
    from stable_baselines3 import PPO
    return PPO.load(str(PPO_MODEL_PATH))


def planner_prompt(obs: dict) -> str:
    warm = int(obs["warm_containers"])
    return "\n".join([
        f"forecast_invocations={obs['predicted_invocations'] * CAPACITY_PER_CONTAINER:.2f}",
        f"current_capacity={warm * CAPACITY_PER_CONTAINER * 1.0:.1f}",
        f"current_latency_ms={obs['latency_ms']:.1f}",
        f"sla_ms={obs['sla_ms']:.1f}",
        f"warm_containers={warm}",
        f"cold_start_rate={obs.get('cold_start_proxy', 0.0):.4f}",
        f"capacity_limit=50",
    ])


def run_ablation_config(
    exp_id: str,
    description: str,
    forecast_name: str,
    actual_conc: np.ndarray,
    forecast_conc: np.ndarray,
    use_planner: bool,
    use_ppo: bool,
    planner_prov,
    fallback_prov,
    ppo_model,
) -> tuple[dict, list[dict]]:
    per_seed_rows = []
    sys_prompt = (
        "Return ONLY JSON with keys: recommended_action, rationale, confidence, "
        "container_delta, expected_latency_ms, sla_risk."
    )

    for seed in SEEDS:
        sim = ServerlessSimulator(sla_ms=SLA_MS, initial_warm=4, seed=seed)
        shield = SafetyShield(min_containers=1, max_containers=50, cooldown_steps=1)

        planner_calls = 0
        planner_fallbacks = 0
        planner_influenced = 0
        shield_overrides = 0

        def policy_fn(obs: dict) -> str:
            nonlocal planner_calls, planner_fallbacks, planner_influenced, shield_overrides

            rule_act = reactive_rule_action(obs)
            ppo_act = None
            if use_ppo and ppo_model is not None:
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
                    sla_ms=float(obs.get("sla_ms", SLA_MS)),
                    max_containers=50,
                )
                a_int, _ = ppo_model.predict(vec, deterministic=True)
                ppo_act = ACTION_MAP[int(a_int)]

            plan_act = None
            plan_risk = "low"
            if use_planner:
                planner_calls += 1
                res = planner_prov.call(sys_prompt, planner_prompt(obs))
                if res.fallback_used or res.plan_dict is None:
                    planner_fallbacks += 1
                    fb = fallback_prov.call(sys_prompt, planner_prompt(obs))
                    plan_dict = fb.plan_dict or {"recommended_action": rule_act, "sla_risk": "low"}
                else:
                    plan_dict = res.plan_dict
                plan_act = plan_dict["recommended_action"]
                plan_risk = plan_dict.get("sla_risk", "low")

            # Hierarchy:
            # - Rules only: rule_act
            # - Planner + Rules (E3): planner recommendation guides action
            # - PPO only (E4/E5): ppo_act
            # - Planner + PPO (E6): PPO is primary; planner overrides only on high SLA risk
            #   when PPO proposes passive NO_OP/REUSE
            if use_ppo and ppo_act is not None:
                candidate = ppo_act
                if use_planner and plan_act in ("PREWARM", "SCALE_OUT") and plan_risk == "high" and ppo_act in ("NO_OP", "REUSE"):
                    candidate = plan_act
                    planner_influenced += 1
            elif use_planner and plan_act is not None:
                candidate = plan_act
                if plan_act != rule_act:
                    planner_influenced += 1
            else:
                candidate = rule_act

            s_res = shield.validate(candidate, {
                "warm_containers": obs["warm_containers"],
                "latency_ms": obs["latency_ms"],
                "sla_target_ms": obs["sla_ms"],
                "step": obs["time_idx"],
            })
            if s_res.was_overridden:
                shield_overrides += 1
            return s_res.approved_action

        history = sim.run(actual_conc, forecast_conc, policy_fn)
        frame = pd.DataFrame([asdict(m) for m in history])
        scale_actions = int((~frame["action"].isin(["NO_OP", "REUSE"])).sum())

        per_seed_rows.append({
            "experiment_id": exp_id,
            "description": description,
            "forecast_provider": forecast_name,
            "planner_provider": planner_prov.name if use_planner else "none",
            "controller": "PPO" if use_ppo else "Rules",
            "seed": seed,
            "steps": len(frame),
            "mean_latency_ms": round(float(frame["latency_ms"].mean()), 3),
            "p95_bucket_mean_latency_ms": round(float(frame["latency_ms"].quantile(0.95)), 3),
            "mean_bucket_p95_latency_ms": round(float(frame["p95_latency_ms"].mean()), 3),
            "sla_violations": int(frame["sla_violation"].sum()),
            "sla_viol_rate": round(float(frame["sla_violation"].mean()), 4),
            "mean_warm_containers": round(float(frame["warm_containers"].mean()), 3),
            "mean_energy_proxy": round(float(frame["energy_proxy"].mean()), 4),
            "cold_start_load_proxy": round(float(frame["cold_start_count"].sum()), 2),
            "cold_start_rate": round(float(frame["cold_start_proxy"].mean()), 4),
            "scaling_actions": scale_actions,
            "shield_overrides": shield_overrides,
            "planner_calls": planner_calls,
            "planner_fallbacks": planner_fallbacks,
            "planner_influenced": planner_influenced,
        })

    df_s = pd.DataFrame(per_seed_rows)
    agg = {
        "experiment_id": exp_id,
        "description": description,
        "forecast_provider": forecast_name,
        "planner_provider": planner_prov.name if use_planner else "none",
        "controller": "PPO" if use_ppo else "Rules",
        "mean_latency_ms": round(float(df_s["mean_latency_ms"].mean()), 2),
        "std_latency_ms": round(float(df_s["mean_latency_ms"].std(ddof=1)), 2),
        "sla_viol_rate": round(float(df_s["sla_viol_rate"].mean()), 4),
        "mean_warm_containers": round(float(df_s["mean_warm_containers"].mean()), 2),
        "mean_energy_proxy": round(float(df_s["mean_energy_proxy"].mean()), 4),
        "std_energy_proxy": round(float(df_s["mean_energy_proxy"].std(ddof=1)), 4),
        "cold_start_load_proxy": round(float(df_s["cold_start_load_proxy"].mean()), 2),
        "scaling_actions": round(float(df_s["scaling_actions"].mean()), 1),
        "shield_overrides": round(float(df_s["shield_overrides"].mean()), 1),
        "planner_calls": int(df_s["planner_calls"].mean()),
        "planner_influenced": round(float(df_s["planner_influenced"].mean()), 1),
        "n_seeds": len(SEEDS),
        "n_steps": int(df_s["steps"].iloc[0]),
        "note": "SIMULATED PROXY via ServerlessSimulator",
    }
    return agg, per_seed_rows


def main():
    df_full = load_azure_workload()
    n_total = len(df_full)
    split = int(n_total * 0.85)
    train_df = df_full.iloc[:split].copy()
    test_df = df_full.iloc[split:].reset_index(drop=True)
    train_mean_dur = float(train_df["mean_duration_seconds"].mean())
    actual_conc = to_concurrency(
        test_df["invocation_count"].to_numpy(dtype=np.float64),
        test_df["mean_duration_seconds"].to_numpy(dtype=np.float64),
    )

    # Forecasts (all leak-free, aligned to 605 test timestamps)
    train_mean_inv = float(train_df["invocation_count"].mean())
    const_conc = to_concurrency(np.full(len(test_df), train_mean_inv), train_mean_dur)

    prev_inv = np.roll(test_df["invocation_count"].to_numpy(dtype=np.float64), 1)
    prev_inv[0] = float(train_df["invocation_count"].iloc[-1])
    persist_conc = to_concurrency(prev_inv, train_mean_dur)

    tft_path = LOG_TFT_PATH if LOG_TFT_PATH.exists() else ORIGINAL_TFT_PATH
    tft_col = "log_tft_predicted_invocations" if tft_path == LOG_TFT_PATH else "tft_prediction"
    tft_inv = load_aligned_prediction(test_df, tft_path, tft_col)
    tft_conc = to_concurrency(tft_inv, train_mean_dur)

    planner_prov = build_provider_from_env()
    fallback_prov = LocalRuleProvider()
    ppo_model = load_ppo()

    configs = [
        ("E0", "No-forecast (train mean), Rules, Rules", "constant_mean", const_conc, False, False),
        ("E1", "Persistence, Rules, Rules", "persistence", persist_conc, False, False),
        ("E2", "Log-TFT, Rules, Rules", "log_tft", tft_conc, False, False),
        ("E3", f"Log-TFT, Planner({planner_prov.name}), Rules", "log_tft", tft_conc, True, False),
        ("E4", "Persistence, Rules, PPO", "persistence", persist_conc, False, True),
        ("E5", "Log-TFT, Rules, PPO", "log_tft", tft_conc, False, True),
        ("E6", f"Log-TFT, Planner({planner_prov.name}), PPO", "log_tft", tft_conc, True, True),
    ]

    agg_rows, seed_rows = [], []
    print("=" * 85)
    print("UNIFIED ABLATION MATRIX E0–E6 (Shared ServerlessSimulator, SLA=200ms, 10 seeds)")
    print("=" * 85)
    for eid, desc, fname, fconc, use_pl, use_ppo in configs:
        agg, srows = run_ablation_config(
            eid, desc, fname, actual_conc, fconc, use_pl, use_ppo,
            planner_prov, fallback_prov, ppo_model,
        )
        agg_rows.append(agg)
        seed_rows.extend(srows)
        print(
            f"  {eid}: lat={agg['mean_latency_ms']:6.1f}ms | SLA_viol={agg['sla_viol_rate']*100:4.1f}% | "
            f"warm={agg['mean_warm_containers']:4.2f} | energy={agg['mean_energy_proxy']:5.3f} | "
            f"shield_ov={agg['shield_overrides']:5.1f} | pl_inf={agg['planner_influenced']:5.1f}"
        )

    pd.DataFrame(agg_rows).to_csv(OUT / "experiment_matrix_results.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(OUT / "experiment_matrix_per_seed.csv", index=False)

    # Plot
    df_r = pd.DataFrame(agg_rows)
    colors = ["#aec6cf", "#fdfd96", "#77dd77", "#b39eb5", "#ffb347", "#ff6961", "#4db6ac"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.suptitle(
        "Corrected Ablation Matrix E0–E6 (Shared ServerlessSimulator, 605 Azure Test Buckets, 10 Seeds)\n"
        "[All metrics are SIMULATED PROXIES; error bars show ±1 SD across seeds]",
        fontsize=11, fontweight="bold",
    )

    panels = [
        (axes[0, 0], "mean_latency_ms", "std_latency_ms", "Mean Latency (ms)", "{:.1f}"),
        (axes[0, 1], "sla_viol_rate", None, "SLA Violation Rate (%)", "{:.1f}%"),
        (axes[1, 0], "mean_energy_proxy", "std_energy_proxy", "Mean Energy Proxy", "{:.3f}"),
        (axes[1, 1], "mean_warm_containers", None, "Mean Warm Containers", "{:.2f}"),
    ]
    for ax, col, err_col, title, fmt in panels:
        vals = df_r[col].to_numpy() * (100.0 if col == "sla_viol_rate" else 1.0)
        yerr = df_r[err_col].to_numpy() if err_col else None
        bars = ax.bar(df_r["experiment_id"], vals, yerr=yerr, capsize=3, color=colors, edgecolor="black")
        ax.set_title(title, fontweight="bold")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (max(vals) * 0.02 if max(vals) > 0 else 0.1),
                    fmt.format(v), ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT / "experiment_matrix_comparison.png", dpi=150, bbox_inches="tight")
    plt.savefig(OUT / "experiment_matrix_comparison.svg", bbox_inches="tight")
    plt.close()
    print(f"\n[OK] Saved experiment_matrix_results.csv, experiment_matrix_per_seed.csv, and comparison PNG/SVG")


if __name__ == "__main__":
    main()

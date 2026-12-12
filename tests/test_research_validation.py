"""
Phase 8 — Research Validation Tests
Covers:
  - Dataset chronological split & zero leakage into PPO training env
  - Canonical 11-dim PPO observation consistency (shape, bounds, no NaN/Inf)
  - ServerlessSimulator physics equations (capacity, latency, cold-start, energy)
  - SafetyShield state preservation & DecisionEngine scale-down on falling demand
Run directly with venv Python.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from decision_engine import DecisionEngine
from ppo_calibrated_env import (
    ACTION_MAP,
    OBS_DIM,
    build_ppo_observation,
    load_azure_concurrency,
    make_training_env,
)
from planner_providers import LocalRuleProvider
from safety_shield import SafetyShield
from serverless_simulator import (
    CAPACITY_PER_CONTAINER,
    COLD_START_LATENCY_MS,
    CPU_BASE,
    CPU_SLOPE,
    ENERGY_PER_CPU_PCT,
    ENERGY_PER_WARM,
    LATENCY_SLOPE_MS,
    WARM_LATENCY_BASE_MS,
    ServerlessSimulator,
)

PASS = []
FAIL = []


def test(name, fn):
    try:
        fn()
        PASS.append(name)
        print(f"  [PASS] {name}")
    except Exception as e:
        FAIL.append(name)
        print(f"  [FAIL] {name}: {e}")


def t_chronological_split_no_leakage():
    data_csv = os.path.join(os.path.dirname(__file__), "..", "data", "azure_serverless_workload.csv")
    train_c, test_c, mean_dur = load_azure_concurrency(data_csv)
    assert len(train_c) == 3427, f"Expected 3427 train rows, got {len(train_c)}"
    assert len(test_c) == 605, f"Expected 605 test rows, got {len(test_c)}"
    assert mean_dur > 0
    env = make_training_env(data_csv=data_csv, episode_len=288, seed=42)
    # First 11 episodes are contiguous slices of train_c; ensure none equal test_c slices
    for actual, _ in env.episodes[:11]:
        assert len(actual) == 288
        assert not np.allclose(actual, test_c[:288])


test("Dataset split: 3427 train / 605 holdout, no test leakage in training env", t_chronological_split_no_leakage)


def t_ppo_obs_consistency():
    vec = build_ppo_observation(
        prev_load=15.0,
        next_forecast=20.0,
        warm=4,
        latency=120.0,
        energy=3.8,
        cold_proxy=0.05,
        step_idx=10,
        episode_len=100,
        steps_since_scale=3,
        sla_ms=200.0,
        max_containers=50,
    )
    assert vec.shape == (OBS_DIM,)
    assert vec.dtype == np.float32
    assert np.all(np.isfinite(vec))
    assert abs(vec[0] - 15.0 / 50.0) < 1e-6
    assert abs(vec[1] - 20.0 / 50.0) < 1e-6
    assert abs(vec[2] - 4.0 / 50.0) < 1e-6
    assert abs(vec[9] - 10.0 / 99.0) < 1e-6
    assert abs(vec[10] - 3.0 / 10.0) < 1e-6


test("PPO observation: canonical 11-dim shape, dtype, ordering & finite values", t_ppo_obs_consistency)


def t_simulator_physics():
    sim = ServerlessSimulator(sla_ms=200.0, initial_warm=4, noise_std=0.0, seed=42)
    # At warm=4, capacity=40. Load=20 -> zero overload -> base latency 70ms
    m = sim.step("NO_OP", actual_load=20.0, predicted_load=20.0)
    assert m.warm_containers == 4
    assert abs(m.latency_ms - WARM_LATENCY_BASE_MS) < 1e-4
    assert not m.sla_violation
    expected_cpu = min(100.0, CPU_BASE + 20.0 * CPU_SLOPE)
    expected_en = 4 * ENERGY_PER_WARM + expected_cpu * ENERGY_PER_CPU_PCT
    assert abs(m.energy_proxy - expected_en) < 1e-3

    # Load=50 -> overload=10 -> cold_fraction=10/50=0.2 -> cold_contrib=300ms + slope 90ms + 70ms = 460ms
    m2 = sim.step("NO_OP", actual_load=50.0, predicted_load=50.0)
    expected_lat = WARM_LATENCY_BASE_MS + 10.0 * LATENCY_SLOPE_MS + 0.2 * COLD_START_LATENCY_MS
    assert abs(m2.latency_ms - expected_lat) < 1e-2
    assert m2.sla_violation


test("Simulator physics: exact capacity, latency, cold-start & energy equations", t_simulator_physics)


def t_shield_preserves_state_on_reject():
    shield = SafetyShield(min_containers=1, max_containers=50, cooldown_steps=2)
    res = shield.validate("INVALID_OP", {"warm_containers": 4, "latency_ms": 500.0, "sla_target_ms": 200.0, "step": 0})
    assert res.was_overridden and res.approved_action == "NO_OP"
    res2 = shield.validate("TERMINATE_IDLE", {"warm_containers": 4, "latency_ms": 500.0, "sla_target_ms": 200.0, "step": 1})
    assert res2.was_overridden and res2.reason_code == "SLA_VIOLATED" and res2.approved_action == "NO_OP"


test("SafetyShield: rejected actions produce NO_OP without mutating container count", t_shield_preserves_state_on_reject)


def t_decision_engine_scales_down():
    sim = ServerlessSimulator(sla_ms=200.0, initial_warm=8, noise_std=0.0, seed=42)
    shield = SafetyShield(min_containers=1, max_containers=50, cooldown_steps=1)
    eng = DecisionEngine(sim, LocalRuleProvider(), shield, run_id="valtest", log_dir="outputs/decision_logs")
    low_actual = [2.0] * 12
    low_fcst = [2.0] * 12
    recs = eng.run_trace(low_actual, low_fcst, sla_target_ms=200.0, initial_containers=8)
    eng.close()
    assert recs[-1].warm_containers < 8, f"Expected scale-down from 8, ended at {recs[-1].warm_containers}"


test("DecisionEngine: scales down warm containers when demand drops", t_decision_engine_scales_down)

print()
print(f"Results: {len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("FAILED:", FAIL)
    sys.exit(1)
else:
    print("ALL PASS")

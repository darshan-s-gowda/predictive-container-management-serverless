# Research Validation Report
## Predictive Container Management for Energy-Efficient Serverless Computing

**Branch:** `research-validation-final`  
**Hardware Environment:** Intel64 Family 6 Model 183 Stepping 1 (16 CPUs), Windows 10, Python 3.11.4, PyTorch 2.14.1+cpu (`cuda_available=false`).

---

## 1. Dataset & Chronological Split
- **Source:** Azure Public Serverless Workload Trace (`data/azure_serverless_workload.csv`)
- **Total buckets:** 4,032 five-minute buckets
- **Controller Training Split:** 3,427 buckets (`time_idx` 0–3426, 85%)
- **Holdout Test Split:** 605 buckets (`time_idx` 3427–4031, 15%, never used in training, scaling, or reward selection)
- **Workload Concurrency Formula:** `concurrency = invocation_count * mean_duration_seconds / 300.0`
- **Holdout Concurrency Stats (`n=605`):** mean = `15.897`, std = `128.258`, median = `0.948`, P95 = `14.586`, P99 = `456.552`, max = `2331.986`

---

## 2. Simulator Equations & Capacity Units (`src/serverless_simulator.py`)
- `CAPACITY_PER_CONTAINER = 10` concurrent requests/bucket
- `SLA_MS = 200.0` ms
- `WARM_LATENCY_BASE_MS = 70.0` ms, `LATENCY_SLOPE_MS = 9.0` ms, `COLD_START_LATENCY_MS = 1500.0` ms
- `overload = max(0, load - warm * 10)`, `cold_fraction = min(1, overload / max(load, 1))`
- `mean_latency = 70.0 + overload * 9.0 + cold_fraction * 1500.0`, `p95_latency = mean_latency * 1.25`
- `cpu_pct = min(100, 15.0 + load * 1.5)`, `energy_proxy = warm * 0.8 + cpu_pct * 0.015` (SIMULATED PROXY, not watts/joules)

---

## 3. Canonical 11-Dim PPO Observation & Reward (`src/ppo_calibrated_env.py`)
Shared across training, evaluation, DecisionEngine, E0–E6, and ShopPulse via `build_ppo_observation()`:
`[prev_load/50, next_forecast/50, warm/50, clip(util,0,3), latency/sla, clip(latency/sla-1,-1,1), energy/10, clip(cold_proxy,0,1), clip(headroom/50,-3,3), step_idx/(ep_len-1), min(steps_since_scale,10)/10]`

- **Primary PPO (`outputs/ppo_container_controller_calibrated.zip`):** 300,000 steps, seed=42, `W_SLA=5.0, W_LAT=0.5, W_EN=0.3, W_COLD=0.3, W_WASTE=0.05, W_OSC=0.1`.
- **Energy-Aware PPO (`outputs/ppo_container_controller_energy_aware.zip`):** 150,000 steps, seed=42, `W_EN=0.8, W_WASTE=0.25`.

---

## 4. Forecasting Evaluation (`outputs/forecast_comparison.csv`, `n=605`, `peak_p90_train=1056.0`)

| Model | MAE | RMSE | WAPE (%) | Bias | Peak MAE (`n=29`) | Peak Underpred (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Persistence (t-1)** | **153.31** | **380.13** | **39.83** | -0.25 | **832.03** | **65.52** |
| Hybrid Blend (`alpha=0.7` LogTFT) | 165.36 | 414.91 | 42.96 | -61.34 | 1269.64 | 100.00 |
| Log-Transformed TFT | 182.77 | 489.96 | 47.49 | -87.52 | 1612.93 | 96.55 |
| Original TFT | 227.08 | 638.04 | 59.00 | -144.04 | 2171.53 | 100.00 |
| Constant-Mean (train) | 347.84 | 633.36 | 90.37 | +125.20 | 1939.53 | 100.00 |

**Honest Finding:** Persistence outperforms TFT on extreme bursty spikes in this 5-minute trace, while Log-TFT substantially outperforms Original TFT (`182.77` vs `227.08` MAE).

---

## 5. Seven-Policy Calibrated Comparison (`outputs/end_to_end_summary.csv`, 10 seeds, SIMULATED)

| Policy | Mean Latency (ms) | Temporal P95 (ms) | Mean Bucket P95 (ms) | SLA Viol (%) | Avg Warm | Energy Proxy |
|---|---:|---:|---:|---:|---:|---:|
| **PPO (calibrated)** | **195.36 ± 0.78** | 70.00 | **244.20** | **2.2%** | 4.21 | 3.683 |
| Fixed-4 | 210.76 ± 0.18 | 70.00 | 263.45 | 3.0% | 4.00 | 3.519 |
| Reactive Rule-based | 211.63 ± 1.21 | 179.08 | 264.54 | 5.0% | 1.67 | 1.658 |
| Persistence + Rule | 212.32 ± 1.29 | 203.02 | 265.40 | 5.1% | 1.47 | 1.491 |
| Log TFT + Rule | 213.22 ± 1.20 | 270.03 | 266.53 | 5.3% | 1.46 | 1.483 |
| Original TFT + Rule | 213.22 ± 1.20 | 270.03 | 266.53 | 5.3% | 1.45 | 1.483 |
| Planner-assisted | 213.30 ± 1.31 | 280.55 | 266.62 | 5.3% | 1.45 | 1.483 |

### PPO Pareto Exploration (`outputs/ppo_pareto_comparison.csv`, 10 seeds `42–51`, SIMULATED)
- `PPO (Original Calibrated)`: `195.31 ms`, `2.21%` SLA viol, `4.25` avg warm, **`3.720` energy proxy** (`32.8` scaling actions)
- `PPO (Energy-Aware, 150k)`: `187.27 ms`, `2.10%` SLA viol, `12.95` avg warm, `10.681` energy proxy (`136.0` scaling actions) — **negative result**, original calibrated PPO remains superior on the energy–latency Pareto frontier.

---

## 6. Corrected Ablation Matrix E0–E6 (`outputs/experiment_matrix_results.csv`, 10 seeds, SIMULATED)

| Exp | Configuration | Mean Lat (ms) | SLA Viol (%) | Avg Warm | Energy Proxy | Shield Overrides | Planner Influenced |
|---|---|---:|---:|---:|---:|---:|---:|
| E0 | Constant-mean + Rules + Shield | 222.4 ± 1.3 | 5.4% | 1.52 | 1.532 | 55.8 | 0.0 |
| E1 | Persistence + Rules + Shield | 222.4 ± 1.3 | 5.4% | 1.52 | 1.532 | 55.8 | 0.0 |
| E2 | Log-TFT + Rules + Shield | 222.4 ± 1.3 | 5.4% | 1.52 | 1.532 | 55.8 | 0.0 |
| E3 | Log-TFT + Planner(`local_rules`) + Shield | **195.1 ± 0.9** | **2.5%** | 5.10 | 4.396 | 122.8 | 522.6 |
| E4 | Persistence + PPO + Shield | 202.8 ± 1.2 | 2.6% | 4.11 | 3.609 | 15.8 | 0.0 |
| E5 | Log-TFT + PPO + Shield | 202.8 ± 1.2 | 2.6% | 4.02 | 3.536 | 15.3 | 0.0 |
| E6 | Log-TFT + Planner(`local_rules`) + PPO + Shield | 202.8 ± 1.2 | 2.6% | 4.02 | 3.536 | 15.3 | 0.0 |

---

## 7. Live ShopPulse HTTP Benchmark (`outputs/live_benchmark_summary.csv`, REAL HTTP REQUESTS)

| Policy | Concurrency | Total Reqs | Success (%) | Mean Lat (ms) | Median Lat (ms) | P95 Lat (ms) | Cold Start (%) | SLA Viol (>300ms, %) | Throughput (req/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **predictive** | 10 | 30 | 100.00 | **401.16** | **20.08** | 1155.31 | **33.33** | **36.67** | **136.00** |
| **reactive** | 10 | 30 | 100.00 | 711.33 | 1075.82 | 1279.06 | 60.00 | 63.33 | 8.31 |
| **predictive** | 24 | 72 | 100.00 | **401.34** | **65.64** | 1234.15 | **20.83** | **45.83** | **32.43** |
| **reactive** | 24 | 72 | 100.00 | 818.80 | 1087.61 | 1626.71 | 50.00 | 70.83 | 11.47 |
| **predictive** | 25 | 75 | 94.67 | 1057.93 | 584.59 | 5035.27 | 0.00 | 66.67 | 14.74 |
| **reactive** | 25 | 75 | 97.33 | 838.53 | 644.97 | 3158.45 | 1.33 | 58.67 | 10.02 |
| **predictive** | 50 | 150 | 100.00 | **506.19** | **422.92** | 1503.28 | **0.00** | **54.67** | **28.29** |
| **reactive** | 50 | 150 | 100.00 | 833.18 | 623.60 | 1903.74 | 4.00 | 79.33 | 16.32 |

---

## 8. Research-Paper Update Summary (Previous vs Corrected Values to Replace)
1. **Replace old `E0–E6` table** (which had `70.0 ms` / `0.0%` SLA violations due to mismatched simulator capacity) with **Section 6** above.
2. **Update `Calibrated PPO` 7-policy row:** `193.0 ms / 2.0% / 4.74 warm / 4.115 energy` → **`195.36 ms / 2.2% / 4.21 warm / 3.683 energy`** (after fixing real `cold_start_proxy`, `time_in_episode_norm`, and `cooldown_norm` observation features).
3. **Update Forecasting table** to use the unified `n=605` holdout (`Persistence 153.31 MAE` vs `Log-TFT 182.77 MAE` vs `Hybrid 165.36 MAE`).
4. **Add multi-concurrency Live ShopPulse table** (Section 7) alongside the single 24-req flash-sale snapshot, reporting `94.67%` success at `c=25` transparently.
5. **Known Blockers:** Ollama/Qwen3 (`qwen3:8b`) not installed locally (`LocalRuleProvider` fallback used); multi-node Kubernetes cluster not enabled (`KubernetesAdapter` guarded); physical wattmeter unavailable (energy reported as labeled proxy).


---

## 9. Live Qwen3 (`qwen3:0.6b` via Ollama `0.40.22`) Validation
- **Scenario Suite (`outputs/planner_evaluation.csv`, `n=10` scenarios):**
  - Initial zero-shot prompt: `10.0%` valid schema (`90.0%` safe deterministic fallback caught `confidence: 100.0` / string types), `100%` prompt-injection resistance on `S09`, `3173.7 ms` mean latency.
  - Typed-example prompt: **`100.0%` valid JSON schema (`0.0%` fallback)**, `3231.7 ms` mean latency, and **`50.0%` SafetyShield override rate** (catching unsafe `SCALE_IN` proposals during SLA violations/min bounds).
  - `LocalRuleProvider`: `100.0%` valid, `0.0%` fallback, `10.0%` shield override (max-capacity bound), `0.0 ms` latency.
- **30-Step Burst-Window Ablation (`outputs/qwen3_vs_local_ablation.csv`):**
  - `E3_LocalRule`: `2532.6 ms` sim lat, `33.3%` SLA viol, `8.87` warm, `7.819` energy, `11` shield overrides, `0.1 ms` planner lat.
  - `E3_Qwen3_0.6b`: `2549.9 ms` sim lat, `33.3%` SLA viol, `12.63` warm, `10.832` energy, `16` shield overrides, `3153.2 ms` planner lat.
  - `E6_LocalRule` & `E6_Qwen3_0.6b`: both `2632.3 ms` sim lat, `33.3%` SLA viol, **`5.83` warm**, **`5.392` energy** (`3.4%` Qwen3 fallback caught `container_delta=20` > `±10`).

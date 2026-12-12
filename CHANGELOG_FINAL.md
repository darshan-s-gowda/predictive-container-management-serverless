# Final Changelog — Research Validation Phase
**Branch:** `research-validation-final` (from `main` @ `4fd06af`)

## Summary of Fixes & Enhancements
1. **Unified PPO Observation (`src/ppo_calibrated_env.py`):**
   - Extracted `build_ppo_observation()` as the single canonical 11-dim observation builder.
   - Added optional `reward_weights` parameter to `CalibratedServerlessEnv`.
2. **Simulator Consistency & Real Episode Tracking (`src/serverless_simulator.py`, `src/end_to_end_evaluation.py`):**
   - Updated `ServerlessSimulator.run()` to pass real `cold_start_proxy`, `time_idx`, `episode_len`, and `steps_since_scale` in `obs`.
   - Removed hardcoded `0.0 / 0.5 / 0.5` placeholders in `ppo_calibrated_action()`.
3. **Fixed DecisionEngine Unit & Physics Mismatch (`src/decision_engine.py`):**
   - Routed `_apply_action()` through `ServerlessSimulator.step()` (with identical fallback equations).
   - Fixed `forecast_load * 100` unit scaling bug that caused continuous scale-out in replay.
   - Replaced mismatched PPO observation vector with `build_ppo_observation()`.
4. **Fixed E0–E6 Ablation Matrix (`src/run_experiment_matrix.py`):**
   - Replaced mismatched simulator/capacity/SLA equations (`capacity=warm*61.45`, `SLA=300ms`) with shared `ServerlessSimulator` (`CAPACITY_PER_CONTAINER=10`, `SLA_MS=200ms`).
   - Implemented genuine `LocalRuleProvider` planner participation in `E3` and `E6` with `SafetyShield` logging.
   - Exported `outputs/experiment_matrix_per_seed.csv` and SVG/PNG charts.
5. **Added Unified Forecasting Evaluation (`src/evaluate_forecasting_suite.py`):**
   - Evaluated Constant-Mean, Persistence, Original TFT, Log-TFT, and validation-selected Hybrid Blend on identical 605 holdout buckets (`MAE`, `RMSE`, `WAPE`, `Bias`, `Peak MAE`, `Peak Underprediction %`).
6. **PPO Pareto Exploration (`src/train_ppo_pareto.py`):**
   - Trained `ppo_container_controller_energy_aware.zip` (150k steps) and compared honestly against `ppo_container_controller_calibrated.zip` across 10 seeds (`42–51`).
7. **5-Scenario Decision Replay (`src/generate_replay_report.py`):**
   - Validated `stable_low`, `flash_sale_burst`, `sustained_high`, `workload_decrease`, and `bursty_oscillating` scenarios, confirming scale-down on falling demand.
8. **Repeatable Live ShopPulse Benchmark (`src/benchmark_shoppulse.py`, `src/ecommerce_app/server.py`):**
   - Added `/api/control/prewarm_forecast` endpoint and automated alternating benchmark across concurrency `10, 24, 25, 50` (3 reps each).
9. **Targeted Validation Tests (`tests/test_research_validation.py`):**
   - Added automated tests for dataset leakage, observation consistency, simulator equations, SafetyShield state preservation, and scale-down behavior.

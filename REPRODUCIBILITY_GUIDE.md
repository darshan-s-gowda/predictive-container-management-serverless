# Reproducibility Guide
## Predictive Container Management for Energy-Efficient Serverless Computing

All commands run from `D:\major_1` using Python 3.11+ (`.venv`).

---

## 1. Environment Setup
```powershell
cd D:\major_1
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

## 2. Dataset Preprocessing
```powershell
.\.venv\Scripts\python.exe src\preprocess_azure.py
# Output: data/azure_serverless_workload.csv (4,032 five-minute buckets)
```

## 3. Forecast Model Training & Evaluation
```powershell
# Train Original & Log-TFT (chronological training split)
.\.venv\Scripts\python.exe src\train_tft_azure.py

# Unified forecasting suite on identical 605 holdout buckets (time_idx 3427–4031)
.\.venv\Scripts\python.exe src\evaluate_forecasting_suite.py
# Outputs: outputs/forecast_comparison.csv, forecast_predictions.csv, forecast_comparison_chart.png/svg
```

## 4. PPO Training & Pareto Exploration
```powershell
# Primary Calibrated PPO (300,000 steps, seed=42, train split only)
.\.venv\Scripts\python.exe src\train_ppo_calibrated.py

# Energy-Aware PPO Pareto exploration (150,000 steps, seed=42)
.\.venv\Scripts\python.exe src\train_ppo_pareto.py
# Outputs: outputs/ppo_pareto_comparison.csv, ppo_pareto_comparison.png/svg
```

## 5. Planner Testing & Offline Evaluation
```powershell
.\.venv\Scripts\python.exe tests\test_planner_providers.py
.\.venv\Scripts\python.exe src\run_planner_offline_experiment.py
# Outputs: outputs/planner_offline_comparison.csv, planner_offline_comparison.png
```

## 6. Seven-Policy Calibrated Evaluation
```powershell
.\.venv\Scripts\python.exe src\end_to_end_evaluation.py
# Outputs: outputs/end_to_end_results.csv, end_to_end_summary.csv, end_to_end_comparison.png
```

## 7. Unified Ablation Matrix (E0–E6)
```powershell
.\.venv\Scripts\python.exe src\run_experiment_matrix.py
# Outputs: outputs/experiment_matrix_results.csv, experiment_matrix_per_seed.csv, experiment_matrix_comparison.png/svg
```

## 8. Decision Replay (5 Scenarios)
```powershell
.\.venv\Scripts\python.exe src\generate_replay_report.py
# Outputs: outputs/decision_replay.html, decision_replay.png/svg, decision_replay_scenarios.csv
```

## 9. Live ShopPulse Startup & HTTP Benchmarking
```powershell
# Start ShopPulse locally (http://127.0.0.1:8501)
.\.venv\Scripts\python.exe src\ecommerce_app\server.py

# Run repeatable multi-concurrency HTTP benchmark (10, 24, 25, 50 concurrent reqs x 3 reps)
.\.venv\Scripts\python.exe src\benchmark_shoppulse.py
# Outputs: outputs/live_http_requests.csv, live_benchmark_summary.csv, live_benchmark_comparison.png/svg
```

## 10. Prometheus & Grafana Startup (Docker Desktop Required)
```powershell
docker compose -f deploy/docker-compose.yml up -d --build
# ShopPulse:  http://127.0.0.1:8501
# Prometheus: http://127.0.0.1:9090
# Grafana:    http://127.0.0.1:3000 (admin / admin)
```

## 11. Automated Test Suite (59 Tests)
```powershell
.\.venv\Scripts\python.exe tests\run_calibrated_env_tests.py
.\.venv\Scripts\python.exe tests\test_planner_providers.py
.\.venv\Scripts\python.exe tests\test_decision_engine.py
.\.venv\Scripts\python.exe tests\test_executor_adapter.py
.\.venv\Scripts\python.exe tests\test_monitoring_feedback.py
.\.venv\Scripts\python.exe tests\test_live_ecommerce_and_adapters.py
.\.venv\Scripts\python.exe tests\test_research_validation.py
```

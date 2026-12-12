"""
Phase 2 — Reproducible Forecasting Baselines & Evaluation Suite
================================================================
Evaluates all forecasting models on IDENTICAL chronological holdout
timestamps (time_idx 3427–4031, 605 buckets) with zero data leakage:
  1. Constant-mean baseline (fitted on train split only)
  2. Persistence baseline (t-1 observed invocation count)
  3. Original TFT (outputs/tft_azure_holdout_predictions.csv)
  4. Log-transformed TFT (outputs/tft_azure_log_predictions.csv)
  5. Validation-selected Hybrid (Persistence + Log-TFT blend tuned on
     internal chronological validation slice time_idx 2900–3224)

Outputs:
  outputs/forecast_comparison.csv
  outputs/forecast_predictions.csv
  outputs/forecast_comparison_chart.png
  outputs/forecast_comparison_chart.svg
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

DATA_PATH = ROOT / "data" / "azure_serverless_workload.csv"
ORIG_TFT_PATH = ROOT / "outputs" / "tft_azure_holdout_predictions.csv"
LOG_TFT_PATH = ROOT / "outputs" / "tft_azure_log_predictions.csv"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

SPLIT_85 = 3427  # 85% chronological train/test boundary (605 holdout buckets)


def compute_metrics(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    peak_threshold: float,
    inf_ms_per_step: float,
) -> dict:
    err = y_pred - y_true
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(abs_err) / denom * 100.0) if denom > 0 else float("nan")
    bias = float(np.mean(err))

    peak_mask = y_true >= peak_threshold
    n_peaks = int(peak_mask.sum())
    if n_peaks > 0:
        peak_mae = float(np.mean(abs_err[peak_mask]))
        peak_under_rate = float(np.mean(y_pred[peak_mask] < y_true[peak_mask]) * 100.0)
    else:
        peak_mae = float("nan")
        peak_under_rate = float("nan")

    return {
        "model": name,
        "n_eval": len(y_true),
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "WAPE_pct": round(wape, 2),
        "Bias": round(bias, 2),
        "peak_threshold_train_p90": round(peak_threshold, 2),
        "n_peak_buckets": n_peaks,
        "Peak_MAE": round(peak_mae, 2),
        "Peak_Underprediction_pct": round(peak_under_rate, 2),
        "inference_ms_per_step": round(inf_ms_per_step, 4),
    }


def main():
    df = pd.read_csv(DATA_PATH).sort_values("time_idx").reset_index(drop=True)
    train_df = df[df["time_idx"] < SPLIT_85].copy()
    test_df = df[df["time_idx"] >= SPLIT_85].copy().reset_index(drop=True)

    # Strict training-only statistics (no holdout leakage)
    train_mean = float(train_df["invocation_count"].mean())
    peak_threshold = float(np.percentile(train_df["invocation_count"], 90))

    y_true = test_df["invocation_count"].to_numpy(dtype=np.float64)

    # 1. Constant-mean
    t0 = time.perf_counter()
    pred_const = np.full_like(y_true, train_mean)
    const_ms = (time.perf_counter() - t0) * 1000.0 / len(y_true)

    # 2. Persistence
    t0 = time.perf_counter()
    pred_pers = np.roll(y_true, 1)
    pred_pers[0] = float(train_df["invocation_count"].iloc[-1])
    pers_ms = (time.perf_counter() - t0) * 1000.0 / len(y_true)

    # 3. Original TFT (aligned by time_idx)
    orig_df = pd.read_csv(ORIG_TFT_PATH)
    orig_aligned = test_df[["time_idx"]].merge(
        orig_df[["time_idx", "tft_prediction"]], on="time_idx", how="left"
    )
    if orig_aligned["tft_prediction"].isna().any():
        raise ValueError("Missing aligned Original TFT predictions")
    pred_orig = np.maximum(orig_aligned["tft_prediction"].to_numpy(dtype=np.float64), 0.0)

    # 4. Log-transformed TFT (aligned by time_idx)
    log_df = pd.read_csv(LOG_TFT_PATH)
    log_aligned = test_df[["time_idx"]].merge(
        log_df[["time_idx", "log_tft_predicted_invocations"]], on="time_idx", how="left"
    )
    if log_aligned["log_tft_predicted_invocations"].isna().any():
        raise ValueError("Missing aligned Log-TFT predictions")
    pred_log = np.maximum(log_aligned["log_tft_predicted_invocations"].to_numpy(dtype=np.float64), 0.0)

    # 5. Hybrid (selected on pre-holdout chronological slice 3225..3426, never touching 3427+)
    val_df = df[(df["time_idx"] >= 3225) & (df["time_idx"] < SPLIT_85)].copy().reset_index(drop=True)
    val_log = val_df[["time_idx"]].merge(
        log_df[["time_idx", "log_tft_predicted_invocations"]], on="time_idx", how="left"
    )["log_tft_predicted_invocations"].to_numpy(dtype=np.float64)
    val_true = val_df["invocation_count"].to_numpy(dtype=np.float64)
    val_pers = np.roll(val_true, 1)
    val_pers[0] = float(df[df["time_idx"] == 3224]["invocation_count"].iloc[0])

    best_alpha, best_val_mae = 0.5, float("inf")
    for alpha in np.linspace(0.0, 1.0, 11):
        blend = alpha * val_log + (1.0 - alpha) * val_pers
        v_mae = float(np.mean(np.abs(blend - val_true)))
        if v_mae < best_val_mae:
            best_val_mae = v_mae
            best_alpha = float(alpha)

    pred_hybrid = np.maximum(best_alpha * pred_log + (1.0 - best_alpha) * pred_pers, 0.0)

    rows = [
        compute_metrics("Constant-Mean (train)", y_true, pred_const, peak_threshold, const_ms),
        compute_metrics("Persistence (t-1)", y_true, pred_pers, peak_threshold, pers_ms),
        compute_metrics("Original TFT", y_true, pred_orig, peak_threshold, 0.0),
        compute_metrics("Log-Transformed TFT", y_true, pred_log, peak_threshold, 0.0),
        compute_metrics(f"Hybrid Blend (alpha={best_alpha:.1f} LogTFT)", y_true, pred_hybrid, peak_threshold, pers_ms),
    ]
    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT / "forecast_comparison.csv", index=False)

    pred_out = pd.DataFrame({
        "time_idx": test_df["time_idx"],
        "actual_invocations": y_true,
        "constant_mean": pred_const,
        "persistence": pred_pers,
        "original_tft": pred_orig,
        "log_tft": pred_log,
        "hybrid_blend": pred_hybrid,
    })
    pred_out.to_csv(OUT / "forecast_predictions.csv", index=False)

    # 4-panel figure: actual vs predicted, peak zoom, residuals, metrics bar
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        f"Forecasting Evaluation on Identical Chronological Holdout (time_idx 3427–4031, n=605)\n"
        f"Train Peak Threshold (P90) = {peak_threshold:.1f} invocations | Val-selected Hybrid alpha={best_alpha:.1f}",
        fontsize=11, fontweight="bold",
    )

    t = test_df["time_idx"].to_numpy()
    ax = axes[0, 0]
    ax.plot(t, y_true, label="Actual", color="#1f2937", linewidth=1.2)
    ax.plot(t, pred_pers, label="Persistence", color="#3b82f6", alpha=0.7, linewidth=1.0)
    ax.plot(t, pred_log, label="Log-TFT", color="#10b981", alpha=0.85, linewidth=1.1)
    ax.set_title("Actual vs. Predicted Invocations (Holdout)", fontweight="bold")
    ax.set_ylabel("Invocations / 5-min")
    ax.legend(fontsize=8)

    # Peak zoom around highest spike
    peak_i = int(np.argmax(y_true))
    lo, hi = max(0, peak_i - 25), min(len(y_true), peak_i + 25)
    ax = axes[0, 1]
    ax.plot(t[lo:hi], y_true[lo:hi], label="Actual", color="#1f2937", linewidth=1.5)
    ax.plot(t[lo:hi], pred_pers[lo:hi], label="Persistence", color="#3b82f6", linestyle="--")
    ax.plot(t[lo:hi], pred_log[lo:hi], label="Log-TFT", color="#10b981")
    ax.plot(t[lo:hi], pred_hybrid[lo:hi], label="Hybrid", color="#f59e0b")
    ax.set_title("Peak-Demand Zoom Window", fontweight="bold")
    ax.legend(fontsize=8)

    # Residuals boxplot (clipped for readability)
    ax = axes[1, 0]
    res_data = [
        pred_const - y_true,
        pred_pers - y_true,
        pred_orig - y_true,
        pred_log - y_true,
        pred_hybrid - y_true,
    ]
    ax.boxplot(res_data, tick_labels=["Const", "Persist", "OrigTFT", "LogTFT", "Hybrid"], showfliers=False)
    ax.axhline(0, color="red", linestyle="--", linewidth=0.8)
    ax.set_title("Prediction Residuals (without extreme outliers)", fontweight="bold")
    ax.set_ylabel("Predicted - Actual")

    # MAE / WAPE comparison bar
    ax = axes[1, 1]
    x = np.arange(len(res_df))
    w = 0.38
    ax.bar(x - w / 2, res_df["MAE"], width=w, label="MAE", color="#3b82f6", edgecolor="black")
    ax.bar(x + w / 2, res_df["WAPE_pct"], width=w, label="WAPE (%)", color="#10b981", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(["Const", "Persist", "OrigTFT", "LogTFT", "Hybrid"], rotation=15)
    ax.set_title("MAE and WAPE (%) Comparison", fontweight="bold")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT / "forecast_comparison_chart.png", dpi=150, bbox_inches="tight")
    plt.savefig(OUT / "forecast_comparison_chart.svg", bbox_inches="tight")
    plt.close()

    print("=== FORECASTING EVALUATION (605 Holdout Buckets) ===")
    print(res_df.to_string(index=False))
    print("\n[OK] Saved outputs/forecast_comparison.csv, forecast_predictions.csv, forecast_comparison_chart.png/svg")


if __name__ == "__main__":
    main()

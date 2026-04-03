from __future__ import annotations

import pandas as pd


def relative_improvement(model_value: float, naive_value: float) -> float | None:
    if naive_value == 0:
        return None
    return float((naive_value - model_value) / naive_value)


def build_forecasting_row(
    summary: dict[str, object],
    *,
    model_name: str,
    model_family: str,
    benchmark_regime: str,
    comparison_scope: str,
) -> dict[str, object]:
    metrics = summary["metrics"]
    test = metrics["test"]
    naive = metrics["naive_last_value_test"]
    training = summary.get("training", {})

    return {
        "task": "forecasting",
        "model_name": model_name,
        "model_family": model_family,
        "benchmark_regime": benchmark_regime,
        "comparison_scope": comparison_scope,
        "split_source": training.get("split_source", "ratio_fallback"),
        "node_count": training.get("node_count"),
        "train_samples": training.get("train_samples"),
        "val_samples": training.get("val_samples"),
        "test_samples": training.get("test_samples"),
        "test_mae": float(test["mae"]),
        "test_rmse": float(test["rmse"]),
        "test_mape": float(test["mape"]),
        "naive_test_mae": float(naive["mae"]),
        "naive_test_rmse": float(naive["rmse"]),
        "naive_test_mape": float(naive["mape"]),
        "mae_improvement_vs_naive": relative_improvement(float(test["mae"]), float(naive["mae"])),
        "rmse_improvement_vs_naive": relative_improvement(float(test["rmse"]), float(naive["rmse"])),
        "mape_improvement_vs_naive": relative_improvement(float(test["mape"]), float(naive["mape"])),
    }


def build_anomaly_row(
    summary: dict[str, object],
    *,
    model_name: str,
    detector_family: str,
    benchmark_regime: str,
    comparison_scope: str,
) -> dict[str, object]:
    inner = summary["summary"] if "summary" in summary else summary["summaries"]["traffic_anomaly_scores"]
    row = {
        "task": "anomaly_detection",
        "model_name": model_name,
        "detector_family": detector_family,
        "benchmark_regime": benchmark_regime,
        "comparison_scope": comparison_scope,
        "rows_scored": inner.get("rows", inner.get("rows_scored")),
        "anomaly_count": inner["anomaly_count"],
        "anomaly_rate": inner["anomaly_rate"],
    }
    if "anomaly_threshold" in summary:
        row["anomaly_threshold"] = summary["anomaly_threshold"]
        row["abs_residual_threshold"] = summary["abs_residual_threshold"]
    return row


def render_unified_baseline_markdown(
    forecasting_df: pd.DataFrame,
    anomaly_df: pd.DataFrame,
    *,
    caveat: str,
) -> str:
    lines = ["# Unified Baseline Comparison", ""]
    lines.append("## Caveat")
    lines.append("")
    lines.append(caveat)
    lines.append("")

    lines.append("## Forecasting Baselines")
    lines.append("")
    lines.append(
        "| Model | Family | Regime | Scope | Test MAE | Test RMSE | Test MAPE | MAE vs Naive | RMSE vs Naive | MAPE vs Naive |"
    )
    lines.append(
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|"
    )
    for row in forecasting_df.itertuples(index=False):
        lines.append(
            "| "
            f"{row.model_name} | {row.model_family} | {row.benchmark_regime} | {row.comparison_scope} | "
            f"{row.test_mae:.3f} | {row.test_rmse:.3f} | {row.test_mape:.3f} | "
            f"{row.mae_improvement_vs_naive:.3f} | {row.rmse_improvement_vs_naive:.3f} | {row.mape_improvement_vs_naive:.3f} |"
        )
    lines.append("")

    lines.append("## Anomaly Baselines")
    lines.append("")
    lines.append("| Detector | Family | Regime | Scope | Rows Scored | Anomaly Count | Anomaly Rate |")
    lines.append("|---|---|---|---|---:|---:|---:|")
    for row in anomaly_df.itertuples(index=False):
        lines.append(
            "| "
            f"{row.model_name} | {row.detector_family} | {row.benchmark_regime} | {row.comparison_scope} | "
            f"{int(row.rows_scored)} | {int(row.anomaly_count)} | {float(row.anomaly_rate):.6f} |"
        )
    lines.append("")
    return "\n".join(lines)

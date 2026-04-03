from __future__ import annotations

import pandas as pd

from traffic_anomaly.features.baseline_report import relative_improvement


BASE_GRAPH_EDGE_TYPES = {
    "self_loop",
    "same_segment_opposite_direction",
    "same_segment_multi_direction",
    "shared_endpoint",
}


def filter_base_graph_edges(edge_df: pd.DataFrame) -> pd.DataFrame:
    required = {"src_window_node_index", "dst_window_node_index", "weight", "edge_type"}
    missing = required.difference(edge_df.columns)
    if missing:
        raise ValueError(f"edge_df is missing required columns: {sorted(missing)}")

    filtered = edge_df[edge_df["edge_type"].isin(BASE_GRAPH_EDGE_TYPES)].copy()
    return filtered.sort_values(["src_window_node_index", "dst_window_node_index", "weight"]).reset_index(drop=True)


def build_forecasting_ablation_row(
    summary: dict[str, object],
    *,
    variant_name: str,
    benchmark_regime: str,
    edge_variant: str,
    notes: str,
) -> dict[str, object]:
    metrics = summary["metrics"]
    test = metrics["test"]
    naive = metrics["naive_last_value_test"]
    training = summary.get("training", {})

    return {
        "variant_name": variant_name,
        "task": "forecasting",
        "benchmark_regime": benchmark_regime,
        "edge_variant": edge_variant,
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
        "notes": notes,
    }


def summarize_attribution_variant(
    anomalies_df: pd.DataFrame,
    *,
    variant_name: str,
    uses_pair_context: bool,
    uses_dfai: bool,
    notes: str,
) -> dict[str, object]:
    anomaly_rows = int(len(anomalies_df))
    labels = anomalies_df["attribution_label"] if "attribution_label" in anomalies_df.columns else pd.Series(dtype=object)
    typed_mask = labels.notna() & ~labels.eq("normal")
    typed_rate = float(typed_mask.mean()) if anomaly_rows and not labels.empty else 0.0

    confidence = (
        anomalies_df["attribution_confidence"]
        if "attribution_confidence" in anomalies_df.columns
        else pd.Series(dtype=object)
    )

    return {
        "variant_name": variant_name,
        "task": "attribution",
        "uses_pair_context": bool(uses_pair_context),
        "uses_dfai": bool(uses_dfai),
        "anomaly_rows": anomaly_rows,
        "typed_anomaly_rows": int(typed_mask.sum()),
        "typed_anomaly_rate": typed_rate,
        "paired_context_rows": int(anomalies_df.get("counterpart_observed", pd.Series(dtype=bool)).sum()),
        "dfai_available_rows": int(anomalies_df.get("dfai_available", pd.Series(dtype=bool)).sum()),
        "directional_candidate_rows": int(labels.eq("directional_candidate").sum()),
        "localized_candidate_rows": int(labels.fillna("").str.startswith("localized_").sum()),
        "isolated_candidate_rows": int(labels.fillna("").str.startswith("isolated_").sum()),
        "weather_like_rows": int(labels.eq("weather_like_candidate").sum()),
        "demand_surge_rows": int(labels.eq("demand_surge_candidate").sum()),
        "high_confidence_rows": int(confidence.eq("high").sum()),
        "moderate_confidence_rows": int(confidence.eq("moderate").sum()),
        "notes": notes,
    }


def render_strict_ablation_markdown(
    forecasting_df: pd.DataFrame,
    attribution_df: pd.DataFrame,
    *,
    caveat: str,
) -> str:
    lines = ["# Strict Ablation Suite", ""]
    lines.append("## Caveat")
    lines.append("")
    lines.append(caveat)
    lines.append("")

    lines.append("## Forecasting Ablations")
    lines.append("")
    lines.append("| Variant | Regime | Edge Variant | Test MAE | Test RMSE | Test MAPE | MAE vs Naive | RMSE vs Naive | Notes |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---|")
    for row in forecasting_df.itertuples(index=False):
        lines.append(
            "| "
            f"{row.variant_name} | {row.benchmark_regime} | {row.edge_variant} | "
            f"{row.test_mae:.3f} | {row.test_rmse:.3f} | {row.test_mape:.3f} | "
            f"{row.mae_improvement_vs_naive:.3f} | {row.rmse_improvement_vs_naive:.3f} | {row.notes} |"
        )
    lines.append("")

    lines.append("## Attribution Ablations")
    lines.append("")
    lines.append(
        "| Variant | Pair Context | DFAI | Anomalies | Typed Rows | Typed Rate | Directional | Localized | Isolated | High Confidence | Notes |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in attribution_df.itertuples(index=False):
        lines.append(
            "| "
            f"{row.variant_name} | {row.uses_pair_context} | {row.uses_dfai} | "
            f"{int(row.anomaly_rows)} | {int(row.typed_anomaly_rows)} | {row.typed_anomaly_rate:.3f} | "
            f"{int(row.directional_candidate_rows)} | {int(row.localized_candidate_rows)} | {int(row.isolated_candidate_rows)} | "
            f"{int(row.high_confidence_rows)} | {row.notes} |"
        )
    lines.append("")
    return "\n".join(lines)

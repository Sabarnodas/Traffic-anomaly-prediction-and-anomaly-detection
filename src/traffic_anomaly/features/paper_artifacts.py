from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


MODEL_LABELS = {
    "hist_gradient_boosting_relaxed": "HistGradientBoosting (Relaxed Benchmark)",
    "stgcn_relaxed_window": "STGCN (Relaxed Benchmark)",
    "stgcn_complete_window": "STGCN (Complete-Window Reference)",
    "dcrnn_complete_window": "DCRNN (Complete-Window Reference)",
}

ABLATION_LABELS = {
    "stgcn_complete_window_regime": "Complete-Window Regime Reference",
    "stgcn_relaxed_without_enriched_edges": "Relaxed STGCN Without Enriched Edges",
    "stgcn_relaxed_full_model": "Relaxed STGCN Full Model",
    "residual_only_without_attribution_layer": "Residual Only",
    "pair_context_only_without_dfai": "Pair Context Only",
    "pair_context_plus_dfai_full_model": "Pair Context + DFAI",
}

ANOMALY_LABELS = {
    "isolated_high_volume_candidate": "Isolated High Volume",
    "isolated_low_volume_candidate": "Isolated Low Volume",
    "localized_high_volume_candidate": "Localized High Volume",
    "localized_low_volume_candidate": "Localized Low Volume",
    "directional_candidate": "Directional",
    "weather_like_candidate": "Weather-Like",
    "demand_surge_candidate": "Demand Surge",
}

CASE_SELECTION_PLAN: list[tuple[str, int]] = [
    ("directional_candidate", 3),
    ("weather_like_candidate", 1),
    ("demand_surge_candidate", 1),
    ("localized_high_volume_candidate", 1),
    ("localized_low_volume_candidate", 1),
    ("isolated_high_volume_candidate", 1),
    ("isolated_low_volume_candidate", 1),
]


def build_main_metrics_table(unified_summary: dict[str, object]) -> pd.DataFrame:
    forecasting_df = pd.DataFrame(unified_summary["forecasting_models"]).copy()
    forecasting_df["paper_model_label"] = forecasting_df["model_name"].map(MODEL_LABELS).fillna(
        forecasting_df["model_name"]
    )
    forecasting_df["benchmark_scope"] = np.where(
        forecasting_df["comparison_scope"].eq("official_relaxed_benchmark"),
        "primary",
        "secondary",
    )
    forecasting_df["benchmark_regime_label"] = forecasting_df["benchmark_regime"].map(
        {
            "relaxed_window": "Relaxed Window",
            "complete_window": "Complete Window",
        }
    ).fillna(forecasting_df["benchmark_regime"])

    ordered = forecasting_df.sort_values(
        ["benchmark_scope", "test_mae", "paper_model_label"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    return ordered[
        [
            "paper_model_label",
            "model_family",
            "benchmark_scope",
            "benchmark_regime_label",
            "node_count",
            "train_samples",
            "val_samples",
            "test_samples",
            "test_mae",
            "test_rmse",
            "test_mape",
            "mae_improvement_vs_naive",
            "rmse_improvement_vs_naive",
            "mape_improvement_vs_naive",
        ]
    ]


def build_ablation_table(strict_summary: dict[str, object]) -> pd.DataFrame:
    forecasting = pd.DataFrame(strict_summary["forecasting_ablations"]).copy()
    forecasting["ablation_block"] = "forecasting"
    forecasting["paper_variant_label"] = forecasting["variant_name"].map(ABLATION_LABELS).fillna(
        forecasting["variant_name"]
    )

    attribution = pd.DataFrame(strict_summary["attribution_ablations"]).copy()
    attribution["ablation_block"] = "attribution"
    attribution["paper_variant_label"] = attribution["variant_name"].map(ABLATION_LABELS).fillna(
        attribution["variant_name"]
    )

    all_columns = sorted(set(forecasting.columns).union(set(attribution.columns)))
    forecasting = forecasting.reindex(columns=all_columns)
    attribution = attribution.reindex(columns=all_columns)
    combined = pd.concat([forecasting, attribution], ignore_index=True, sort=False)
    return combined[
        [
            "ablation_block",
            "paper_variant_label",
            "benchmark_regime",
            "edge_variant",
            "uses_pair_context",
            "uses_dfai",
            "test_mae",
            "test_rmse",
            "test_mape",
            "mae_improvement_vs_naive",
            "rmse_improvement_vs_naive",
            "anomaly_rows",
            "typed_anomaly_rows",
            "typed_anomaly_rate",
            "directional_candidate_rows",
            "localized_candidate_rows",
            "isolated_candidate_rows",
            "weather_like_rows",
            "demand_surge_rows",
            "high_confidence_rows",
            "notes",
        ]
    ]


def _iter_case_selection_rows(
    case_studies_df: pd.DataFrame,
    selection_plan: Iterable[tuple[str, int]],
) -> list[pd.DataFrame]:
    rows: list[pd.DataFrame] = []
    for label, count in selection_plan:
        subset = case_studies_df[case_studies_df["attribution_label"].eq(label)].copy()
        if subset.empty:
            continue
        selected = subset.sort_values(
            ["case_rank_score", "max_abs_residual_robust_zscore"],
            ascending=[False, False],
        ).head(count)
        selected["selection_bucket"] = ANOMALY_LABELS.get(label, label)
        rows.append(selected)
    return rows


def build_case_study_table(case_studies_df: pd.DataFrame) -> pd.DataFrame:
    selected_frames = _iter_case_selection_rows(case_studies_df, CASE_SELECTION_PLAN)
    if not selected_frames:
        return pd.DataFrame()

    combined = pd.concat(selected_frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["case_id"]).reset_index(drop=True)
    combined["attribution_label_display"] = combined["attribution_label"].map(ANOMALY_LABELS).fillna(
        combined["attribution_label"]
    )
    combined["selection_order"] = np.arange(1, len(combined) + 1)
    return combined[
        [
            "selection_order",
            "selection_bucket",
            "split",
            "ts_hour",
            "primary_borough",
            "route_label",
            "directions_involved_text",
            "attribution_label_display",
            "attribution_confidence",
            "peak_residual",
            "peak_residual_robust_zscore",
            "dfai",
            "dfai_robust_zscore",
            "case_rank_score",
            "case_narrative",
        ]
    ]


def build_graph_window_selection_frame(
    complete_graph_summary: dict[str, object],
    relaxed_graph_summary: dict[str, object],
) -> pd.DataFrame:
    complete = {
        "window_label": "Complete Window",
        "start_date": complete_graph_summary["window_selection"]["start_date"],
        "end_date": complete_graph_summary["window_selection"]["end_date"],
        "days": int(complete_graph_summary["window_selection"]["days"]),
        "node_count": int(complete_graph_summary["window_graph"]["node_count"]),
        "largest_component_size": int(complete_graph_summary["window_graph"]["largest_component_size"]),
        "mean_degree": float(complete_graph_summary["window_graph"]["mean_degree"]),
        "observed_fraction": 1.0,
        "edge_count_undirected": int(complete_graph_summary["window_graph"]["edge_count_undirected"]),
    }
    relaxed = {
        "window_label": "Relaxed Window",
        "start_date": relaxed_graph_summary["window_selection"]["start_date"],
        "end_date": relaxed_graph_summary["window_selection"]["end_date"],
        "days": int(relaxed_graph_summary["window_selection"]["days"]),
        "node_count": int(relaxed_graph_summary["window_graph"]["node_count"]),
        "largest_component_size": int(relaxed_graph_summary["window_graph"]["largest_component_size"]),
        "mean_degree": float(relaxed_graph_summary["window_graph"]["mean_degree"]),
        "observed_fraction": float(relaxed_graph_summary["observed_fraction"]),
        "edge_count_undirected": int(relaxed_graph_summary["window_graph"]["edge_count_undirected"]),
    }
    return pd.DataFrame([complete, relaxed])


def build_anomaly_type_count_frame(case_studies_df: pd.DataFrame) -> pd.DataFrame:
    counts = (
        case_studies_df.groupby(["attribution_label", "attribution_family"])
        .size()
        .reset_index(name="case_count")
        .sort_values(["case_count", "attribution_label"], ascending=[False, True])
        .reset_index(drop=True)
    )
    counts["attribution_label_display"] = counts["attribution_label"].map(ANOMALY_LABELS).fillna(
        counts["attribution_label"]
    )
    return counts


def render_paper_artifacts_markdown(
    benchmark_summary: dict[str, object],
    main_metrics_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    case_table_df: pd.DataFrame,
    *,
    graph_figure_path: str,
    anomaly_figure_path: str,
    reproducibility_script_path: str,
) -> str:
    benchmark = benchmark_summary["benchmark"]
    primary_rows = main_metrics_df[main_metrics_df["benchmark_scope"].eq("primary")].copy()
    best_primary = primary_rows.sort_values("test_mae").iloc[0]

    lines = ["# Final Paper Artifacts", ""]
    lines.append("## Frozen Benchmark")
    lines.append("")
    lines.append(
        f"Version: `{benchmark['benchmark_version']}`. Samples: `{benchmark['sample_count']}` "
        f"with train/validation/test split `{benchmark['split_counts']['train']}` / "
        f"`{benchmark['split_counts']['validation']}` / `{benchmark['split_counts']['test']}`."
    )
    lines.append("")

    lines.append("## Main Result")
    lines.append("")
    lines.append(
        f"Best primary benchmark model: **{best_primary['paper_model_label']}** with "
        f"MAE `{best_primary['test_mae']:.2f}`, RMSE `{best_primary['test_rmse']:.2f}`, "
        f"and MAE lift over naive `{best_primary['mae_improvement_vs_naive']:.3f}`."
    )
    lines.append("")

    lines.append("## Artifact Paths")
    lines.append("")
    lines.append(f"- Graph window figure: `{graph_figure_path}`")
    lines.append(f"- Top anomaly types figure: `{anomaly_figure_path}`")
    lines.append(f"- Reproducibility script: `{reproducibility_script_path}`")
    lines.append("")

    lines.append("## Table Sizes")
    lines.append("")
    lines.append(f"- Main metrics rows: `{len(main_metrics_df)}`")
    lines.append(f"- Ablation rows: `{len(ablation_df)}`")
    lines.append(f"- Case-study rows: `{len(case_table_df)}`")
    lines.append("")
    return "\n".join(lines)

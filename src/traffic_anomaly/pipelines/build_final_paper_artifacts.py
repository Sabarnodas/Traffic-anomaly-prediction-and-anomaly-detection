from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from traffic_anomaly.config import load_config
from traffic_anomaly.features.paper_artifacts import (
    build_ablation_table,
    build_anomaly_type_count_frame,
    build_case_study_table,
    build_graph_window_selection_frame,
    build_main_metrics_table,
    render_paper_artifacts_markdown,
)


WINDOW_COLORS = {
    "Complete Window": "#B06C49",
    "Relaxed Window": "#2E6171",
}

FAMILY_COLORS = {
    "isolated_volume": "#6C7A89",
    "localized_volume": "#D17A22",
    "directional": "#B13E53",
    "weather_like": "#2E86AB",
    "demand_surge": "#3C8D5A",
}


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _render_graph_window_selection_figure(graph_df: pd.DataFrame, output_path: Path) -> None:
    metric_specs = [
        ("Window Days", "days", "{:.0f}"),
        ("Selected Nodes", "node_count", "{:.0f}"),
        ("Largest Component", "largest_component_size", "{:.0f}"),
        ("Observed Fraction (%)", "observed_fraction_pct", "{:.1f}"),
    ]
    plot_df = graph_df.copy()
    plot_df["observed_fraction_pct"] = plot_df["observed_fraction"] * 100.0

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (title, column, fmt) in zip(axes.flat, metric_specs):
        values = plot_df[column].tolist()
        labels = plot_df["window_label"].tolist()
        colors = [WINDOW_COLORS[label] for label in labels]
        bars = ax.bar(labels, values, color=colors, width=0.6)
        ax.set_title(title, fontsize=12, weight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                fmt.format(value),
                ha="center",
                va="bottom",
                fontsize=10,
            )
        if column == "observed_fraction_pct":
            ax.set_ylim(0, max(values) * 1.18 if values else 1)
        else:
            ax.set_ylim(0, max(values) * 1.15 if values else 1)
    fig.suptitle("Graph Window Selection Comparison", fontsize=15, weight="bold")
    fig.text(
        0.5,
        0.01,
        "Complete window uses fully observed nodes only; relaxed window allows controlled missingness.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _render_top_anomaly_types_figure(count_df: pd.DataFrame, output_path: Path) -> None:
    plot_df = count_df.copy().sort_values(["case_count", "attribution_label_display"], ascending=[True, True])
    colors = [FAMILY_COLORS.get(family, "#4C566A") for family in plot_df["attribution_family"]]

    fig, ax = plt.subplots(figsize=(11, 6.5))
    bars = ax.barh(plot_df["attribution_label_display"], plot_df["case_count"], color=colors)
    ax.set_title("Top Anomaly Types in Event-Level Case Studies", fontsize=15, weight="bold")
    ax.set_xlabel("Case Count")
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, value in zip(bars, plot_df["case_count"]):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{int(value)}",
            va="center",
            fontsize=10,
        )

    legend_handles = [
        Patch(color=color, label=family.replace("_", " ").title())
        for family, color in FAMILY_COLORS.items()
        if family in set(plot_df["attribution_family"])
    ]
    if legend_handles:
        ax.legend(handles=legend_handles, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_final_paper_artifacts(
    config_path: str | Path,
) -> dict[str, object]:
    config = load_config(config_path)
    reports_dir = config.outputs.manifest_path.parent
    paper_dir = reports_dir / "paper_artifacts"
    tables_dir = paper_dir / "tables"
    figures_dir = paper_dir / "figures"
    paper_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    benchmark_summary = _read_json(reports_dir / "relaxed_benchmark_split_summary.json")
    unified_summary = _read_json(reports_dir / "unified_baseline_comparison.json")
    strict_summary = _read_json(reports_dir / "strict_ablation_suite.json")
    complete_graph_summary = _read_json(reports_dir / "graph_summary.json")
    relaxed_graph_summary = _read_json(reports_dir / "relaxed_graph_summary.json")
    case_studies = pd.read_parquet(config.outputs.processed_dir / "stgcn_relaxed_case_studies.parquet")

    main_metrics_df = build_main_metrics_table(unified_summary)
    ablation_df = build_ablation_table(strict_summary)
    case_table_df = build_case_study_table(case_studies)
    graph_window_df = build_graph_window_selection_frame(complete_graph_summary, relaxed_graph_summary)
    anomaly_type_df = build_anomaly_type_count_frame(case_studies)

    main_metrics_out = tables_dir / "main_metrics_table.csv"
    ablation_out = tables_dir / "ablation_table.csv"
    case_table_out = tables_dir / "case_study_table.csv"
    main_metrics_df.to_csv(main_metrics_out, index=False)
    ablation_df.to_csv(ablation_out, index=False)
    case_table_df.to_csv(case_table_out, index=False)

    graph_figure_out = figures_dir / "graph_window_selection.png"
    anomaly_figure_out = figures_dir / "top_anomaly_types.png"
    _render_graph_window_selection_figure(graph_window_df, graph_figure_out)
    _render_top_anomaly_types_figure(anomaly_type_df, anomaly_figure_out)

    reproducibility_script_path = Path("scripts") / "rebuild_final_paper_artifacts.ps1"
    summary_markdown = render_paper_artifacts_markdown(
        benchmark_summary,
        main_metrics_df,
        ablation_df,
        case_table_df,
        graph_figure_path=str(graph_figure_out),
        anomaly_figure_path=str(anomaly_figure_out),
        reproducibility_script_path=str(reproducibility_script_path),
    )
    summary_out = paper_dir / "PAPER_RESULTS_SUMMARY.md"
    summary_out.write_text(summary_markdown, encoding="utf-8")

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "benchmark_version": benchmark_summary["benchmark"]["benchmark_version"],
        "outputs": {
            "main_metrics_table": str(main_metrics_out),
            "ablation_table": str(ablation_out),
            "case_study_table": str(case_table_out),
            "graph_window_selection_figure": str(graph_figure_out),
            "top_anomaly_types_figure": str(anomaly_figure_out),
            "summary_markdown": str(summary_out),
            "reproducibility_script": str(reproducibility_script_path),
        },
        "table_sizes": {
            "main_metrics_rows": int(len(main_metrics_df)),
            "ablation_rows": int(len(ablation_df)),
            "case_study_rows": int(len(case_table_df)),
        },
        "highlights": {
            "best_primary_model": str(main_metrics_df.iloc[0]["paper_model_label"]),
            "best_primary_mae": float(main_metrics_df.iloc[0]["test_mae"]),
            "directional_case_count": int(
                anomaly_type_df.loc[
                    anomaly_type_df["attribution_label"].eq("directional_candidate"),
                    "case_count",
                ].sum()
            ),
        },
    }
    manifest_out = paper_dir / "paper_artifacts_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build final paper-ready tables, figures, and manifest artifacts.")
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to the YAML configuration file.")
    args = parser.parse_args()

    manifest = build_final_paper_artifacts(args.config)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

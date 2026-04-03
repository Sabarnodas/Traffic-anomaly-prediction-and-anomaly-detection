from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from traffic_anomaly.config import load_config
from traffic_anomaly.features.baseline_report import (
    build_anomaly_row,
    build_forecasting_row,
    render_unified_baseline_markdown,
)


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_unified_baseline_comparison(
    config_path: str | Path,
) -> dict[str, object]:
    config = load_config(config_path)
    processed_dir = config.outputs.processed_dir
    reports_dir = config.outputs.manifest_path.parent
    reports_dir.mkdir(parents=True, exist_ok=True)

    baseline_manifest = _read_json(reports_dir / "baseline_manifest.json")
    stgcn_complete = _read_json(reports_dir / "stgcn_training_summary.json")
    dcrnn_complete = _read_json(reports_dir / "dcrnn_training_summary.json")
    stgcn_relaxed = _read_json(reports_dir / "stgcn_relaxed_training_summary.json")
    relaxed_anomaly = _read_json(reports_dir / "stgcn_relaxed_anomaly_summary.json")
    tabular_relaxed = _read_json(reports_dir / "tabular_relaxed_baseline_summary.json")

    forecasting_rows = [
        build_forecasting_row(
            stgcn_complete,
            model_name="stgcn_complete_window",
            model_family="graph_neural_network",
            benchmark_regime="complete_window",
            comparison_scope="secondary_complete_window",
        ),
        build_forecasting_row(
            dcrnn_complete,
            model_name="dcrnn_complete_window",
            model_family="graph_recurrent_network",
            benchmark_regime="complete_window",
            comparison_scope="secondary_complete_window",
        ),
        build_forecasting_row(
            tabular_relaxed,
            model_name="hist_gradient_boosting_relaxed",
            model_family="non_graph_tabular",
            benchmark_regime="relaxed_window",
            comparison_scope="official_relaxed_benchmark",
        ),
        build_forecasting_row(
            stgcn_relaxed,
            model_name="stgcn_relaxed_window",
            model_family="graph_neural_network",
            benchmark_regime="relaxed_window",
            comparison_scope="official_relaxed_benchmark",
        ),
    ]
    forecasting_df = pd.DataFrame(forecasting_rows).sort_values(
        ["comparison_scope", "test_mae"],
        ascending=[True, True],
    ).reset_index(drop=True)

    anomaly_rows = [
        build_anomaly_row(
            baseline_manifest,
            model_name="seasonal_median_mad",
            detector_family="historical_profile",
            benchmark_regime="full_history",
            comparison_scope="broad_historical_reference",
        ),
        build_anomaly_row(
            relaxed_anomaly,
            model_name="stgcn_relaxed_residual_detector",
            detector_family="forecast_residual",
            benchmark_regime="relaxed_window",
            comparison_scope="official_relaxed_benchmark",
        ),
    ]
    anomaly_df = pd.DataFrame(anomaly_rows)

    forecasting_out = processed_dir / "unified_forecasting_baseline_table.csv"
    anomaly_out = processed_dir / "unified_anomaly_baseline_table.csv"
    forecasting_df.to_csv(forecasting_out, index=False)
    anomaly_df.to_csv(anomaly_out, index=False)

    caveat = (
        "Absolute metrics are directly comparable inside the same benchmark regime only. "
        "The official paper benchmark is the frozen relaxed-window split; complete-window models are kept "
        "as secondary reference baselines because they use a different node set and time window."
    )
    markdown = render_unified_baseline_markdown(
        forecasting_df,
        anomaly_df,
        caveat=caveat,
    )
    markdown_out = reports_dir / "unified_baseline_comparison.md"
    markdown_out.write_text(markdown, encoding="utf-8")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "outputs": {
            "forecasting_table_csv": str(forecasting_out),
            "anomaly_table_csv": str(anomaly_out),
            "markdown_report": str(markdown_out),
        },
        "forecasting_models": forecasting_df.to_dict("records"),
        "anomaly_detectors": anomaly_df.to_dict("records"),
        "caveat": caveat,
    }

    summary_out = reports_dir / "unified_baseline_comparison.json"
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the unified paper-ready baseline comparison report.")
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to the YAML configuration file.")
    args = parser.parse_args()

    summary = build_unified_baseline_comparison(args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

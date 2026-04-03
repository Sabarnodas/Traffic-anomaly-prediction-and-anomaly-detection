from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from traffic_anomaly.config import load_config
from traffic_anomaly.features.ablation import (
    build_forecasting_ablation_row,
    filter_base_graph_edges,
    render_strict_ablation_markdown,
    summarize_attribution_variant,
)
from traffic_anomaly.features.attribution import (
    add_directional_pair_context,
    classify_anomaly_attribution,
)
from traffic_anomaly.pipelines.train_stgcn_relaxed_baseline import train_stgcn_relaxed_baseline


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_strict_ablation_suite(
    config_path: str | Path,
) -> dict[str, object]:
    config = load_config(config_path)
    processed_dir = config.outputs.processed_dir
    reports_dir = config.outputs.manifest_path.parent
    reports_dir.mkdir(parents=True, exist_ok=True)

    relaxed_edges = pd.read_parquet(processed_dir / "traffic_relaxed_graph_edges.parquet")
    base_edges = filter_base_graph_edges(relaxed_edges)
    base_edges_out = processed_dir / "traffic_relaxed_graph_edges_base_ablation.parquet"
    base_edges.to_parquet(base_edges_out, index=False)

    full_model_summary = train_stgcn_relaxed_baseline(
        config_path,
        edge_path=processed_dir / "traffic_relaxed_graph_edges.parquet",
        model_output_name="stgcn_relaxed_full_model_ablation_reference.pt",
        summary_output_name="stgcn_relaxed_full_model_ablation_reference_summary.json",
        predictions_output_name="stgcn_relaxed_full_model_ablation_reference_test_predictions.parquet",
        random_seed=42,
    )
    base_edge_summary = train_stgcn_relaxed_baseline(
        config_path,
        edge_path=base_edges_out,
        model_output_name="stgcn_relaxed_base_edges_ablation.pt",
        summary_output_name="stgcn_relaxed_base_edges_ablation_summary.json",
        predictions_output_name="stgcn_relaxed_base_edges_test_predictions.parquet",
        random_seed=42,
    )

    stgcn_complete = _read_json(reports_dir / "stgcn_training_summary.json")

    forecasting_rows = [
        build_forecasting_ablation_row(
            stgcn_complete,
            variant_name="stgcn_complete_window_regime",
            benchmark_regime="complete_window",
            edge_variant="complete_window_reference",
            notes="Regime ablation reference using only fully observed nodes in the short complete campaign.",
        ),
        build_forecasting_ablation_row(
            base_edge_summary,
            variant_name="stgcn_relaxed_without_enriched_edges",
            benchmark_regime="relaxed_window",
            edge_variant="base_topology_only",
            notes="Removes roadway-continuation, two-hop, and training-similarity edges from the relaxed graph.",
        ),
        build_forecasting_ablation_row(
            full_model_summary,
            variant_name="stgcn_relaxed_full_model",
            benchmark_regime="relaxed_window",
            edge_variant="enriched_topology_plus_similarity",
            notes="Full relaxed STGCN with controlled missingness and enriched adjacency.",
        ),
    ]
    forecasting_df = pd.DataFrame(forecasting_rows)

    anomaly_scores = pd.read_parquet(processed_dir / "stgcn_relaxed_anomaly_scores.parquet")
    nodes = pd.read_parquet(processed_dir / "traffic_relaxed_graph_nodes.parquet")
    full_attribution = pd.read_parquet(processed_dir / "stgcn_relaxed_anomaly_attribution.parquet")

    residual_only_anomalies = anomaly_scores[anomaly_scores["is_anomaly"]].copy()
    residual_only_out = processed_dir / "stgcn_relaxed_residual_only_ablation.parquet"
    residual_only_anomalies.to_parquet(residual_only_out, index=False)

    pair_only = add_directional_pair_context(anomaly_scores, nodes)
    pair_only["dfai_available"] = False
    pair_only["dfai_robust_zscore"] = np.nan
    pair_only_attributed = classify_anomaly_attribution(
        pair_only,
        dfai_imbalance_threshold=float("inf"),
    )
    pair_only_anomalies = pair_only_attributed[pair_only_attributed["is_anomaly"]].copy()
    pair_only_out = processed_dir / "stgcn_relaxed_pair_only_ablation.parquet"
    pair_only_anomalies.to_parquet(pair_only_out, index=False)

    attribution_rows = [
        summarize_attribution_variant(
            residual_only_anomalies,
            variant_name="residual_only_without_attribution_layer",
            uses_pair_context=False,
            uses_dfai=False,
            notes="Raw residual detector output without pairing or DFAI-based typing.",
        ),
        summarize_attribution_variant(
            pair_only_anomalies,
            variant_name="pair_context_only_without_dfai",
            uses_pair_context=True,
            uses_dfai=False,
            notes="Directional pair context enabled, but DFAI imbalance evidence removed.",
        ),
        summarize_attribution_variant(
            full_attribution,
            variant_name="pair_context_plus_dfai_full_model",
            uses_pair_context=True,
            uses_dfai=True,
            notes="Full residual attribution layer with directional pairing and DFAI thresholds.",
        ),
    ]
    attribution_df = pd.DataFrame(attribution_rows)

    forecasting_out = processed_dir / "strict_forecasting_ablation_table.csv"
    attribution_out = processed_dir / "strict_attribution_ablation_table.csv"
    forecasting_df.to_csv(forecasting_out, index=False)
    attribution_df.to_csv(attribution_out, index=False)

    caveat = (
        "The strict ablation suite keeps the official frozen relaxed benchmark as the primary comparison. "
        "The complete-window STGCN remains a regime reference only, because its node set and time span differ from the relaxed benchmark."
    )
    markdown = render_strict_ablation_markdown(
        forecasting_df,
        attribution_df,
        caveat=caveat,
    )
    markdown_out = reports_dir / "strict_ablation_suite.md"
    markdown_out.write_text(markdown, encoding="utf-8")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "outputs": {
            "base_edges": str(base_edges_out),
            "full_model_ablation_reference": str(reports_dir / "stgcn_relaxed_full_model_ablation_reference_summary.json"),
            "residual_only_ablation": str(residual_only_out),
            "pair_only_ablation": str(pair_only_out),
            "forecasting_table_csv": str(forecasting_out),
            "attribution_table_csv": str(attribution_out),
            "markdown_report": str(markdown_out),
        },
        "forecasting_ablations": forecasting_df.to_dict("records"),
        "attribution_ablations": attribution_df.to_dict("records"),
        "base_edge_count": int(len(base_edges)),
        "enriched_edge_count": int(len(relaxed_edges)),
        "caveat": caveat,
    }

    summary_out = reports_dir / "strict_ablation_suite.json"
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the strict paper ablation suite.")
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to the YAML configuration file.")
    args = parser.parse_args()

    summary = build_strict_ablation_suite(args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

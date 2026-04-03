from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from traffic_anomaly.config import load_config
from traffic_anomaly.features.graph import (
    build_graph_edges,
    build_graph_node_catalog,
    build_relaxed_window_panel,
    build_similarity_edges,
    enrich_window_edges,
    filter_edges_for_window,
    select_best_relaxed_window,
    summarize_graph_connectivity,
)


def build_relaxed_graph_artifacts(
    config_path: str | Path,
    *,
    min_days: int = 14,
    min_presence_ratio: float = 0.5,
) -> dict:
    config = load_config(config_path)
    processed_dir = config.outputs.processed_dir
    reports_dir = config.outputs.manifest_path.parent
    reports_dir.mkdir(parents=True, exist_ok=True)

    traffic_hourly = pd.read_parquet(processed_dir / "traffic_hourly.parquet")
    segment_registry = pd.read_parquet(processed_dir / "segment_registry.parquet")

    node_catalog = build_graph_node_catalog(traffic_hourly, segment_registry)
    base_edges = build_graph_edges(node_catalog)
    relaxed_window = select_best_relaxed_window(
        traffic_hourly,
        min_days=min_days,
        min_presence_ratio=min_presence_ratio,
    )
    selected_nodes, imputed_panel, mask_panel = build_relaxed_window_panel(
        traffic_hourly,
        node_catalog,
        relaxed_window,
        min_presence_ratio=min_presence_ratio,
    )
    base_window_edges = filter_edges_for_window(base_edges, selected_nodes)
    enriched_window_edges = enrich_window_edges(base_window_edges, selected_nodes)
    similarity_edges = build_similarity_edges(imputed_panel, train_ratio=0.7, corr_threshold=0.9, top_k=2)
    if not similarity_edges.empty:
        enriched_window_edges = (
            pd.concat([enriched_window_edges, similarity_edges], ignore_index=True)
            .sort_values(["src_window_node_index", "dst_window_node_index", "weight"], ascending=[True, True, False])
            .drop_duplicates(subset=["src_window_node_index", "dst_window_node_index"], keep="first")
            .reset_index(drop=True)
        )

    nodes_out = processed_dir / "traffic_relaxed_graph_nodes.parquet"
    mask_out = processed_dir / "traffic_relaxed_graph_mask.parquet"
    panel_out = processed_dir / "traffic_relaxed_graph_panel.parquet"
    edges_out = processed_dir / "traffic_relaxed_graph_edges.parquet"

    selected_nodes.to_parquet(nodes_out, index=False)
    mask_panel.to_parquet(mask_out, index=False)
    imputed_panel.to_parquet(panel_out, index=False)
    enriched_window_edges.to_parquet(edges_out, index=False)

    raw_mask = mask_panel.drop(columns=["ts_hour"])
    graph_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "window_selection": {
            "start_date": relaxed_window.start_date,
            "end_date": relaxed_window.end_date,
            "days": relaxed_window.days,
            "selected_node_count": int(len(selected_nodes)),
            "avg_presence_ratio": float(relaxed_window.avg_presence_ratio),
            "score": int(relaxed_window.score),
            "min_presence_ratio": float(min_presence_ratio),
        },
        "window_graph": summarize_graph_connectivity(
            selected_nodes,
            enriched_window_edges,
            node_column="window_node_index",
            src_column="src_window_node_index",
            dst_column="dst_window_node_index",
        ),
        "observed_fraction": float(raw_mask.to_numpy().mean()),
        "edge_type_counts": enriched_window_edges["edge_type"].value_counts().to_dict(),
    }

    summary_out = reports_dir / "relaxed_graph_summary.json"
    summary_out.write_text(json.dumps(graph_summary, indent=2), encoding="utf-8")

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "outputs": {
            "traffic_relaxed_graph_nodes": str(nodes_out),
            "traffic_relaxed_graph_mask": str(mask_out),
            "traffic_relaxed_graph_panel": str(panel_out),
            "traffic_relaxed_graph_edges": str(edges_out),
            "relaxed_graph_summary": str(summary_out),
        },
        "summaries": {
            "traffic_relaxed_graph_nodes": {"rows": int(len(selected_nodes))},
            "traffic_relaxed_graph_panel": {
                "rows": int(len(imputed_panel)),
                "columns": int(len(imputed_panel.columns) - 1),
            },
            "traffic_relaxed_graph_mask": {
                "rows": int(len(mask_panel)),
                "observed_fraction": float(raw_mask.to_numpy().mean()),
            },
            "traffic_relaxed_graph_edges": {"rows": int(len(enriched_window_edges))},
        },
    }

    manifest_out = reports_dir / "relaxed_graph_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build relaxed graph artifacts with controlled missingness.")
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to the YAML configuration file.")
    parser.add_argument("--min-days", type=int, default=14, help="Minimum contiguous days in the selected window.")
    parser.add_argument(
        "--min-presence-ratio",
        type=float,
        default=0.5,
        help="Minimum fraction of window days a node must be observed to be retained.",
    )
    args = parser.parse_args()
    manifest = build_relaxed_graph_artifacts(
        args.config,
        min_days=args.min_days,
        min_presence_ratio=args.min_presence_ratio,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from traffic_anomaly.config import load_config
from traffic_anomaly.features.graph import (
    build_complete_window_panel,
    build_graph_edges,
    build_graph_node_catalog,
    filter_edges_for_window,
    select_best_complete_window,
    summarize_graph_connectivity,
)


def build_graph_artifacts(config_path: str | Path) -> dict:
    config = load_config(config_path)
    processed_dir = config.outputs.processed_dir
    reports_dir = config.outputs.manifest_path.parent
    reports_dir.mkdir(parents=True, exist_ok=True)

    traffic_hourly = pd.read_parquet(processed_dir / "traffic_hourly.parquet")
    segment_registry = pd.read_parquet(processed_dir / "segment_registry.parquet")

    node_catalog = build_graph_node_catalog(traffic_hourly, segment_registry)
    edge_catalog = build_graph_edges(node_catalog)
    best_window = select_best_complete_window(traffic_hourly, min_days=7)
    selected_nodes, window_panel = build_complete_window_panel(traffic_hourly, node_catalog, best_window)
    window_edges = filter_edges_for_window(edge_catalog, selected_nodes)

    node_out = processed_dir / "traffic_graph_nodes.parquet"
    edge_out = processed_dir / "traffic_graph_edges.parquet"
    window_nodes_out = processed_dir / "traffic_graph_window_nodes.parquet"
    window_edges_out = processed_dir / "traffic_graph_window_edges.parquet"
    panel_out = processed_dir / "traffic_graph_window_panel.parquet"

    node_catalog.to_parquet(node_out, index=False)
    edge_catalog.to_parquet(edge_out, index=False)
    selected_nodes.to_parquet(window_nodes_out, index=False)
    window_edges.to_parquet(window_edges_out, index=False)
    window_panel.to_parquet(panel_out, index=False)

    graph_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "full_graph": summarize_graph_connectivity(
            node_catalog,
            edge_catalog,
            node_column="node_index",
            src_column="src_node_index",
            dst_column="dst_node_index",
        ),
        "window_graph": summarize_graph_connectivity(
            selected_nodes,
            window_edges,
            node_column="window_node_index",
            src_column="src_window_node_index",
            dst_column="dst_window_node_index",
        ),
        "window_selection": {
            "start_date": best_window.start_date,
            "end_date": best_window.end_date,
            "days": best_window.days,
            "complete_node_count": best_window.complete_node_count,
            "score": best_window.score,
        },
        "edge_type_counts_full": edge_catalog["edge_type"].value_counts().to_dict(),
        "edge_type_counts_window": window_edges["edge_type"].value_counts().to_dict(),
    }

    summary_out = reports_dir / "graph_summary.json"
    summary_out.write_text(json.dumps(graph_summary, indent=2), encoding="utf-8")

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "outputs": {
            "traffic_graph_nodes": str(node_out),
            "traffic_graph_edges": str(edge_out),
            "traffic_graph_window_nodes": str(window_nodes_out),
            "traffic_graph_window_edges": str(window_edges_out),
            "traffic_graph_window_panel": str(panel_out),
            "graph_summary": str(summary_out),
        },
        "summaries": {
            "traffic_graph_nodes": {"rows": int(len(node_catalog))},
            "traffic_graph_edges": {"rows": int(len(edge_catalog))},
            "traffic_graph_window_nodes": {"rows": int(len(selected_nodes))},
            "traffic_graph_window_edges": {"rows": int(len(window_edges))},
            "traffic_graph_window_panel": {
                "rows": int(len(window_panel)),
                "columns": int(len(window_panel.columns) - 1),
            },
        },
    }

    manifest_out = reports_dir / "graph_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build graph artifacts for STGCN/DCRNN-style modeling.")
    parser.add_argument(
        "--config",
        default="configs/datasets.yaml",
        help="Path to the YAML configuration file.",
    )
    args = parser.parse_args()
    manifest = build_graph_artifacts(args.config)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

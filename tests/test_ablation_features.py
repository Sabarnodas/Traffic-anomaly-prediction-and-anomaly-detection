from __future__ import annotations

import unittest

import pandas as pd

from traffic_anomaly.features.ablation import (
    build_forecasting_ablation_row,
    filter_base_graph_edges,
    render_strict_ablation_markdown,
    summarize_attribution_variant,
)


class AblationFeatureTests(unittest.TestCase):
    def test_filter_base_graph_edges_removes_enriched_edge_types(self) -> None:
        frame = pd.DataFrame(
            [
                {"src_window_node_index": 0, "dst_window_node_index": 0, "weight": 1.0, "edge_type": "self_loop"},
                {
                    "src_window_node_index": 0,
                    "dst_window_node_index": 1,
                    "weight": 0.6,
                    "edge_type": "same_segment_opposite_direction",
                },
                {
                    "src_window_node_index": 1,
                    "dst_window_node_index": 2,
                    "weight": 0.45,
                    "edge_type": "roadway_continuation",
                },
            ]
        )

        filtered = filter_base_graph_edges(frame)

        self.assertEqual(len(filtered), 2)
        self.assertNotIn("roadway_continuation", filtered["edge_type"].tolist())

    def test_summarize_attribution_variant_counts_typed_labels(self) -> None:
        anomalies = pd.DataFrame(
            [
                {
                    "attribution_label": "directional_candidate",
                    "attribution_confidence": "moderate",
                    "counterpart_observed": True,
                    "dfai_available": True,
                },
                {
                    "attribution_label": "isolated_high_volume_candidate",
                    "attribution_confidence": "low",
                    "counterpart_observed": False,
                    "dfai_available": False,
                },
                {
                    "attribution_label": "demand_surge_candidate",
                    "attribution_confidence": "high",
                    "counterpart_observed": True,
                    "dfai_available": False,
                },
            ]
        )

        summary = summarize_attribution_variant(
            anomalies,
            variant_name="full",
            uses_pair_context=True,
            uses_dfai=True,
            notes="test",
        )

        self.assertEqual(summary["typed_anomaly_rows"], 3)
        self.assertEqual(summary["directional_candidate_rows"], 1)
        self.assertEqual(summary["isolated_candidate_rows"], 1)
        self.assertEqual(summary["demand_surge_rows"], 1)
        self.assertEqual(summary["high_confidence_rows"], 1)

    def test_render_strict_ablation_markdown_contains_sections(self) -> None:
        forecasting_df = pd.DataFrame(
            [
                build_forecasting_ablation_row(
                    {
                        "training": {"split_source": "frozen_benchmark"},
                        "metrics": {
                            "test": {"mae": 10.0, "rmse": 12.0, "mape": 0.2},
                            "naive_last_value_test": {"mae": 20.0, "rmse": 24.0, "mape": 0.3},
                        },
                    },
                    variant_name="model_a",
                    benchmark_regime="relaxed_window",
                    edge_variant="base",
                    notes="demo",
                )
            ]
        )
        attribution_df = pd.DataFrame(
            [
                {
                    "variant_name": "variant_a",
                    "uses_pair_context": True,
                    "uses_dfai": False,
                    "anomaly_rows": 5,
                    "typed_anomaly_rows": 4,
                    "typed_anomaly_rate": 0.8,
                    "directional_candidate_rows": 1,
                    "localized_candidate_rows": 1,
                    "isolated_candidate_rows": 2,
                    "high_confidence_rows": 1,
                    "notes": "demo",
                }
            ]
        )

        markdown = render_strict_ablation_markdown(
            forecasting_df,
            attribution_df,
            caveat="Only compare within regime.",
        )

        self.assertIn("# Strict Ablation Suite", markdown)
        self.assertIn("## Forecasting Ablations", markdown)
        self.assertIn("## Attribution Ablations", markdown)


if __name__ == "__main__":
    unittest.main()

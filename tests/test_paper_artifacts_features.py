from __future__ import annotations

import unittest

import pandas as pd

from traffic_anomaly.features.paper_artifacts import (
    build_ablation_table,
    build_anomaly_type_count_frame,
    build_case_study_table,
    build_graph_window_selection_frame,
    build_main_metrics_table,
    render_paper_artifacts_markdown,
)


class PaperArtifactsFeatureTests(unittest.TestCase):
    def test_build_main_metrics_table_orders_primary_models_first(self) -> None:
        summary = {
            "forecasting_models": [
                {
                    "model_name": "stgcn_complete_window",
                    "model_family": "graph",
                    "benchmark_regime": "complete_window",
                    "comparison_scope": "secondary_complete_window",
                    "node_count": 10,
                    "train_samples": 1,
                    "val_samples": 1,
                    "test_samples": 1,
                    "test_mae": 5.0,
                    "test_rmse": 6.0,
                    "test_mape": 0.3,
                    "mae_improvement_vs_naive": 0.1,
                    "rmse_improvement_vs_naive": 0.1,
                    "mape_improvement_vs_naive": 0.1,
                },
                {
                    "model_name": "hist_gradient_boosting_relaxed",
                    "model_family": "tabular",
                    "benchmark_regime": "relaxed_window",
                    "comparison_scope": "official_relaxed_benchmark",
                    "node_count": 20,
                    "train_samples": 2,
                    "val_samples": 2,
                    "test_samples": 2,
                    "test_mae": 2.0,
                    "test_rmse": 3.0,
                    "test_mape": 0.2,
                    "mae_improvement_vs_naive": 0.2,
                    "rmse_improvement_vs_naive": 0.2,
                    "mape_improvement_vs_naive": 0.2,
                },
            ]
        }

        table = build_main_metrics_table(summary)

        self.assertEqual(table.iloc[0]["benchmark_scope"], "primary")
        self.assertIn("HistGradientBoosting", table.iloc[0]["paper_model_label"])

    def test_build_case_study_table_applies_selection_recipe(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "case_id": "a",
                    "split": "test",
                    "ts_hour": "2020-01-01 00:00:00",
                    "primary_borough": "Queens",
                    "route_label": "A",
                    "directions_involved_text": "NB",
                    "attribution_label": "directional_candidate",
                    "attribution_confidence": "moderate",
                    "peak_residual": 10.0,
                    "peak_residual_robust_zscore": 4.0,
                    "dfai": 0.1,
                    "dfai_robust_zscore": 3.0,
                    "case_rank_score": 12.0,
                    "case_narrative": "Directional case",
                    "max_abs_residual_robust_zscore": 4.0,
                },
                {
                    "case_id": "b",
                    "split": "test",
                    "ts_hour": "2020-01-01 01:00:00",
                    "primary_borough": "Queens",
                    "route_label": "B",
                    "directions_involved_text": "NB",
                    "attribution_label": "weather_like_candidate",
                    "attribution_confidence": "high",
                    "peak_residual": -10.0,
                    "peak_residual_robust_zscore": 5.0,
                    "dfai": 0.0,
                    "dfai_robust_zscore": 0.0,
                    "case_rank_score": 11.0,
                    "case_narrative": "Weather case",
                    "max_abs_residual_robust_zscore": 5.0,
                },
                {
                    "case_id": "c",
                    "split": "test",
                    "ts_hour": "2020-01-01 02:00:00",
                    "primary_borough": "Queens",
                    "route_label": "C",
                    "directions_involved_text": "SB",
                    "attribution_label": "demand_surge_candidate",
                    "attribution_confidence": "high",
                    "peak_residual": 20.0,
                    "peak_residual_robust_zscore": 6.0,
                    "dfai": 0.0,
                    "dfai_robust_zscore": 0.0,
                    "case_rank_score": 10.0,
                    "case_narrative": "Demand case",
                    "max_abs_residual_robust_zscore": 6.0,
                },
            ]
        )

        table = build_case_study_table(frame)

        self.assertEqual(len(table), 3)
        self.assertIn("Directional", table["selection_bucket"].tolist()[0])

    def test_build_ablation_table_combines_forecasting_and_attribution(self) -> None:
        summary = {
            "forecasting_ablations": [
                {
                    "variant_name": "stgcn_relaxed_full_model",
                    "benchmark_regime": "relaxed_window",
                    "edge_variant": "full",
                    "test_mae": 1.0,
                    "test_rmse": 2.0,
                    "test_mape": 0.3,
                    "mae_improvement_vs_naive": 0.1,
                    "rmse_improvement_vs_naive": 0.1,
                    "notes": "demo",
                }
            ],
            "attribution_ablations": [
                {
                    "variant_name": "pair_context_plus_dfai_full_model",
                    "uses_pair_context": True,
                    "uses_dfai": True,
                    "anomaly_rows": 5,
                    "typed_anomaly_rows": 5,
                    "typed_anomaly_rate": 1.0,
                    "directional_candidate_rows": 2,
                    "localized_candidate_rows": 1,
                    "isolated_candidate_rows": 1,
                    "weather_like_rows": 1,
                    "demand_surge_rows": 0,
                    "high_confidence_rows": 1,
                    "notes": "demo",
                }
            ],
        }

        table = build_ablation_table(summary)

        self.assertEqual(set(table["ablation_block"]), {"forecasting", "attribution"})

    def test_build_graph_window_selection_frame_uses_complete_and_relaxed_inputs(self) -> None:
        complete = {
            "window_selection": {"start_date": "2015-01-01", "end_date": "2015-01-09", "days": 9},
            "window_graph": {
                "node_count": 10,
                "largest_component_size": 2,
                "mean_degree": 1.0,
                "edge_count_undirected": 12,
            },
        }
        relaxed = {
            "window_selection": {"start_date": "2020-01-01", "end_date": "2020-01-16", "days": 16},
            "window_graph": {
                "node_count": 20,
                "largest_component_size": 18,
                "mean_degree": 3.0,
                "edge_count_undirected": 40,
            },
            "observed_fraction": 0.56,
        }

        frame = build_graph_window_selection_frame(complete, relaxed)

        self.assertEqual(frame.iloc[0]["observed_fraction"], 1.0)
        self.assertAlmostEqual(frame.iloc[1]["observed_fraction"], 0.56)

    def test_build_anomaly_type_count_frame_counts_labels(self) -> None:
        frame = pd.DataFrame(
            [
                {"attribution_label": "directional_candidate", "attribution_family": "directional"},
                {"attribution_label": "directional_candidate", "attribution_family": "directional"},
                {"attribution_label": "weather_like_candidate", "attribution_family": "weather_like"},
            ]
        )

        counts = build_anomaly_type_count_frame(frame)

        self.assertEqual(int(counts.iloc[0]["case_count"]), 2)
        self.assertEqual(counts.iloc[0]["attribution_label"], "directional_candidate")

    def test_render_paper_artifacts_markdown_contains_summary_lines(self) -> None:
        benchmark = {"benchmark": {"benchmark_version": "v1", "sample_count": 10, "split_counts": {"train": 6, "validation": 2, "test": 2}}}
        main_df = pd.DataFrame(
            [
                {
                    "paper_model_label": "Model A",
                    "benchmark_scope": "primary",
                    "test_mae": 1.0,
                    "test_rmse": 2.0,
                    "mae_improvement_vs_naive": 0.3,
                }
            ]
        )
        ablation_df = pd.DataFrame([{"x": 1}])
        case_df = pd.DataFrame([{"y": 1}])

        markdown = render_paper_artifacts_markdown(
            benchmark,
            main_df,
            ablation_df,
            case_df,
            graph_figure_path="graph.png",
            anomaly_figure_path="types.png",
            reproducibility_script_path="rebuild.ps1",
        )

        self.assertIn("# Final Paper Artifacts", markdown)
        self.assertIn("Best primary benchmark model", markdown)
        self.assertIn("rebuild.ps1", markdown)


if __name__ == "__main__":
    unittest.main()

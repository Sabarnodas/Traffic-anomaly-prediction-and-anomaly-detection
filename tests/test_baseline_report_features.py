from __future__ import annotations

import unittest

import pandas as pd

from traffic_anomaly.features.baseline_report import (
    build_anomaly_row,
    build_forecasting_row,
    relative_improvement,
    render_unified_baseline_markdown,
)


class BaselineReportFeatureTests(unittest.TestCase):
    def test_relative_improvement_prefers_lower_error(self) -> None:
        self.assertAlmostEqual(relative_improvement(80.0, 100.0), 0.2)
        self.assertIsNone(relative_improvement(80.0, 0.0))

    def test_build_rows_and_render_markdown(self) -> None:
        forecasting_summary = {
            "training": {"split_source": "frozen_benchmark", "node_count": 10, "train_samples": 20, "val_samples": 5, "test_samples": 5},
            "metrics": {
                "test": {"mae": 80.0, "rmse": 120.0, "mape": 0.2},
                "naive_last_value_test": {"mae": 100.0, "rmse": 150.0, "mape": 0.3},
            },
        }
        anomaly_summary = {
            "summary": {"rows_scored": 1000, "anomaly_count": 25, "anomaly_rate": 0.025},
            "anomaly_threshold": 3.0,
            "abs_residual_threshold": 50.0,
        }

        forecasting_row = build_forecasting_row(
            forecasting_summary,
            model_name="test_model",
            model_family="tabular",
            benchmark_regime="relaxed_window",
            comparison_scope="official_relaxed_benchmark",
        )
        anomaly_row = build_anomaly_row(
            anomaly_summary,
            model_name="test_detector",
            detector_family="residual",
            benchmark_regime="relaxed_window",
            comparison_scope="official_relaxed_benchmark",
        )

        markdown = render_unified_baseline_markdown(
            pd.DataFrame([forecasting_row]),
            pd.DataFrame([anomaly_row]),
            caveat="metrics are regime-specific",
        )

        self.assertIn("Forecasting Baselines", markdown)
        self.assertIn("Anomaly Baselines", markdown)
        self.assertIn("test_model", markdown)
        self.assertIn("test_detector", markdown)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

import numpy as np

from traffic_anomaly.features.tabular_baseline import build_tabular_baseline_features, regression_metrics
from traffic_anomaly.pipelines.train_stgcn_relaxed_baseline import MaskedWindowedSplit


class TabularBaselineFeatureTests(unittest.TestCase):
    def test_build_tabular_baseline_features_uses_observed_targets_only(self) -> None:
        x = np.array(
            [
                [
                    [[1.0, 1.0], [10.0, 1.0]],
                    [[2.0, 1.0], [11.0, 1.0]],
                    [[3.0, 1.0], [12.0, 1.0]],
                    [[4.0, 1.0], [13.0, 1.0]],
                ]
            ],
            dtype=np.float32,
        )
        y = np.array([[5.0, 14.0]], dtype=np.float32)
        y_mask = np.array([[1.0, 0.0]], dtype=np.float32)
        split = MaskedWindowedSplit(
            x=x,
            y=y,
            y_mask=y_mask,
            target_timestamps=["2025-01-01 04:00:00"],
        )

        features = build_tabular_baseline_features(split)

        self.assertEqual(len(features), 1)
        self.assertEqual(features.loc[0, "window_node_index"], 0)
        self.assertEqual(features.loc[0, "lag_1_volume"], 4.0)
        self.assertEqual(features.loc[0, "lag_12_volume"], 1.0)
        self.assertEqual(features.loc[0, "target_volume"], 5.0)

    def test_regression_metrics_returns_expected_values(self) -> None:
        metrics = regression_metrics(
            np.array([10.0, 20.0, 30.0], dtype=np.float32),
            np.array([12.0, 18.0, 33.0], dtype=np.float32),
        )

        self.assertAlmostEqual(metrics["mae"], (2.0 + 2.0 + 3.0) / 3.0, places=6)
        self.assertGreater(metrics["rmse"], 0.0)
        self.assertGreater(metrics["mape"], 0.0)


if __name__ == "__main__":
    unittest.main()

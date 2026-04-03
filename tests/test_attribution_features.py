from __future__ import annotations

import unittest

import pandas as pd

from traffic_anomaly.features.attribution import (
    add_directional_pair_context,
    build_dfai_profile,
    classify_anomaly_attribution,
    score_dfai_context,
)


class AttributionFeatureTests(unittest.TestCase):
    def test_add_directional_pair_context_marks_pair_patterns(self) -> None:
        nodes = pd.DataFrame(
            {
                "segment_id": [100, 100, 200],
                "direction": ["NB", "SB", "EB"],
                "window_node_index": [0, 1, 2],
                "node_key": ["100__NB", "100__SB", "200__EB"],
            }
        )
        scored = pd.DataFrame(
            {
                "segment_id": [100, 100, 200],
                "ts_hour": pd.to_datetime(["2020-11-10 08:00:00"] * 3),
                "direction": ["NB", "SB", "EB"],
                "window_node_index": [0, 1, 2],
                "node_key": ["100__NB", "100__SB", "200__EB"],
                "predicted_volume": [100.0, 90.0, 80.0],
                "actual_volume": [180.0, 95.0, 20.0],
                "target_observed": [1, 1, 1],
                "residual": [80.0, 5.0, -60.0],
                "abs_residual": [80.0, 5.0, 60.0],
                "residual_robust_zscore": [9.0, 0.5, -8.0],
                "is_anomaly": [True, False, True],
                "anomaly_direction": ["high_volume", "normal", "low_volume"],
                "anomaly_severity": ["moderate", "normal", "moderate"],
            }
        )

        contextualized = add_directional_pair_context(scored, nodes)
        nb_row = contextualized.loc[contextualized["node_key"] == "100__NB"].iloc[0]
        eb_row = contextualized.loc[contextualized["node_key"] == "200__EB"].iloc[0]

        self.assertTrue(bool(nb_row["segment_has_opposite_direction"]))
        self.assertEqual(nb_row["counterpart_observed_node_key"], "100__SB")
        self.assertEqual(nb_row["pair_pattern"], "one_sided_with_normal_counterpart")
        self.assertEqual(eb_row["pair_pattern"], "no_segment_pair")

    def test_dfai_scoring_and_classification_assigns_candidate_labels(self) -> None:
        train_dfai = pd.DataFrame(
            {
                "segment_id": [100, 100, 100, 100, 200, 200, 200, 200],
                "hour": [8, 8, 9, 9, 8, 8, 9, 9],
                "dfai": [0.02, 0.01, -0.01, 0.0, 0.03, 0.02, 0.01, 0.0],
                "has_bidirectional_pair": [True] * 8,
            }
        )
        profile = build_dfai_profile(train_dfai, min_segment_hour_samples=2, min_segment_samples=4)

        rows = pd.DataFrame(
            {
                "segment_id": [100, 100, 200],
                "hour": [8, 9, 8],
                "dfai": [0.015, -0.005, 0.7],
                "has_bidirectional_pair": [True, True, True],
                "is_anomaly": [True, True, True],
                "anomaly_direction": ["high_volume", "low_volume", "high_volume"],
                "pair_pattern": [
                    "paired_same_sign_high",
                    "paired_same_sign_low",
                    "one_sided_with_normal_counterpart",
                ],
            }
        )

        scored = score_dfai_context(rows, profile)
        classified = classify_anomaly_attribution(scored, dfai_imbalance_threshold=2.0)

        self.assertEqual(
            classified["attribution_label"].tolist(),
            [
                "demand_surge_candidate",
                "weather_like_candidate",
                "directional_candidate",
            ],
        )
        self.assertEqual(
            classified["dfai_regime"].tolist(),
            ["balanced", "balanced", "directionally_skewed"],
        )


if __name__ == "__main__":
    unittest.main()

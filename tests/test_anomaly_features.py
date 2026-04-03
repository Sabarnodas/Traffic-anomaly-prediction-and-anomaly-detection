from __future__ import annotations

import unittest

import pandas as pd

from traffic_anomaly.features.anomaly import (
    apply_anomaly_threshold,
    build_residual_profile,
    score_residual_anomalies,
)


class AnomalyFeatureTests(unittest.TestCase):
    def test_residual_profile_and_scoring_fallback(self) -> None:
        train = pd.DataFrame(
            {
                "window_node_index": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
                "hour": [8, 8, 8, 9, 9, 8, 8, 8, 9, 9],
                "residual": [1.0, 2.0, 1.5, 0.5, 0.7, -1.0, -1.5, -0.5, -0.2, -0.1],
            }
        )
        profile = build_residual_profile(train, min_node_hour_samples=3, min_node_samples=4)

        rows = pd.DataFrame(
            {
                "window_node_index": [0, 0, 1],
                "hour": [8, 10, 9],
                "residual": [10.0, 2.0, -5.0],
            }
        )
        scored = score_residual_anomalies(rows, profile)

        self.assertEqual(scored.loc[0, "profile_level"], "node_hour")
        self.assertEqual(scored.loc[1, "profile_level"], "node_overall")
        self.assertFalse(scored["residual_robust_zscore"].isna().all())

    def test_apply_anomaly_threshold_sets_direction_and_severity(self) -> None:
        rows = pd.DataFrame(
            {
                "residual_robust_zscore": [0.5, 3.2, -5.0, 7.0],
            }
        )
        labeled = apply_anomaly_threshold(rows, anomaly_threshold=3.0)

        self.assertEqual(labeled["is_anomaly"].tolist(), [False, True, True, True])
        self.assertEqual(labeled["anomaly_direction"].tolist(), ["normal", "high_volume", "low_volume", "high_volume"])
        self.assertEqual(labeled["anomaly_severity"].tolist(), ["normal", "moderate", "severe", "critical"])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

import pandas as pd

from traffic_anomaly.features.gold_labels import build_gold_label_scaffold, summarize_gold_label_scaffold


class GoldLabelFeatureTests(unittest.TestCase):
    def test_build_gold_label_scaffold_adds_manual_review_columns(self) -> None:
        cases = pd.DataFrame(
            {
                "case_id": ["c1", "c2"],
                "split": ["validation", "train"],
                "ts_hour": pd.to_datetime(["2020-11-19 20:00:00", "2020-11-14 02:00:00"]),
                "segment_id": [36803, 33255],
                "primary_borough": ["Manhattan", "Manhattan"],
                "route_label": ["YORK AVENUE", "AVENUE B"],
                "directions_involved_text": ["NB", "NB and SB"],
                "attribution_label": ["directional_candidate", "weather_like_candidate"],
                "attribution_confidence": ["moderate", "high"],
                "peak_direction": ["NB", "NB"],
                "peak_anomaly_direction": ["high_volume", "low_volume"],
                "peak_anomaly_severity": ["critical", "severe"],
                "peak_residual": [284.6, -382.0],
                "max_abs_residual_robust_zscore": [25.86, 11.07],
                "dfai": [0.2785, 0.0],
                "dfai_robust_zscore": [4.46, -0.67],
                "dfai_regime": ["directionally_skewed", "balanced"],
                "case_rank_score": [26.9, 11.7],
                "case_narrative": ["Directional narrative", "Weather narrative"],
            }
        )

        scaffold = build_gold_label_scaffold(cases)

        self.assertEqual(scaffold["review_order"].tolist(), [1, 2])
        self.assertTrue((scaffold["review_status"] == "pending").all())
        self.assertIn("true_anomaly", scaffold.columns)
        self.assertIn("likely_type", scaffold.columns)
        self.assertEqual(scaffold.loc[0, "candidate_label"], "directional_candidate")

    def test_summarize_gold_label_scaffold_counts_rows(self) -> None:
        scaffold = pd.DataFrame(
            {
                "review_order": [1, 2, 3],
                "review_priority_tier": [1, 2, 3],
                "candidate_label": [
                    "directional_candidate",
                    "localized_high_volume_candidate",
                    "isolated_low_volume_candidate",
                ],
                "split": ["validation", "train", "test"],
                "review_status": ["pending", "pending", "reviewed"],
            }
        )

        summary = summarize_gold_label_scaffold(scaffold)

        self.assertEqual(summary["row_count"], 3)
        self.assertEqual(summary["pending_count"], 2)
        self.assertEqual(summary["by_priority_tier"], {1: 1, 2: 1, 3: 1})


if __name__ == "__main__":
    unittest.main()

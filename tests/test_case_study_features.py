from __future__ import annotations

import unittest

import pandas as pd

from traffic_anomaly.features.case_studies import (
    attach_case_narratives,
    build_case_study_markdown,
    build_case_study_table,
)


class CaseStudyFeatureTests(unittest.TestCase):
    def test_build_case_study_table_groups_bidirectional_case(self) -> None:
        anomalies = pd.DataFrame(
            {
                "split": ["train", "train", "validation"],
                "ts_hour": pd.to_datetime(
                    ["2020-11-14 22:00:00", "2020-11-14 22:00:00", "2020-11-19 20:00:00"]
                ),
                "segment_id": [32932, 32932, 36803],
                "direction": ["NB", "SB", "NB"],
                "primary_borough": ["Manhattan", "Manhattan", "Manhattan"],
                "residual": [550.0, 270.0, 280.0],
                "abs_residual": [550.0, 270.0, 280.0],
                "residual_robust_zscore": [9.0, 12.0, 25.0],
                "anomaly_direction": ["high_volume", "high_volume", "high_volume"],
                "anomaly_severity": ["severe", "critical", "critical"],
                "pair_pattern": [
                    "paired_same_sign_high",
                    "paired_same_sign_high",
                    "one_sided_with_normal_counterpart",
                ],
                "pairing_status": ["counterpart_anomalous", "counterpart_anomalous", "counterpart_normal"],
                "dfai": [0.27, 0.27, 0.28],
                "dfai_robust_zscore": [1.8, 1.8, 4.5],
                "dfai_imbalance_threshold": [3.54, 3.54, 3.54],
                "dfai_regime": ["balanced", "balanced", "directionally_skewed"],
                "attribution_label": [
                    "demand_surge_candidate",
                    "demand_surge_candidate",
                    "directional_candidate",
                ],
                "attribution_family": ["demand_surge", "demand_surge", "directional"],
                "attribution_confidence": ["high", "high", "moderate"],
                "attribution_basis": [
                    "paired_same_sign_high_with_balanced_dfai",
                    "paired_same_sign_high_with_balanced_dfai",
                    "one_sided_or_skewed_dfai_pattern",
                ],
                "is_anomaly": [True, True, True],
            }
        )
        registry = pd.DataFrame(
            {
                "segment_id": [32932, 36803],
                "roadway_name": ["FDR DRIVE", "BROADWAY"],
                "from_street": ["E 96 ST", "W 125 ST"],
                "to_street": ["E 102 ST", "W 126 ST"],
                "directions_present": ["NB|SB", "NB|SB"],
            }
        )

        case_studies = build_case_study_table(anomalies, registry)

        self.assertEqual(len(case_studies), 2)
        demand_case = case_studies.loc[
            case_studies["attribution_label"] == "demand_surge_candidate"
        ].iloc[0]
        self.assertEqual(demand_case["rows_in_case"], 2)
        self.assertEqual(demand_case["directions_involved"], "NB|SB")
        self.assertIn("FDR DRIVE", demand_case["route_label"])

    def test_attach_case_narratives_and_markdown_include_focus_labels(self) -> None:
        cases = pd.DataFrame(
            {
                "case_id": ["c1", "c2"],
                "split": ["validation", "train"],
                "ts_hour": pd.to_datetime(["2020-11-19 20:00:00", "2020-11-14 02:00:00"]),
                "segment_id": [36803, 33255],
                "primary_borough": ["Manhattan", "Manhattan"],
                "roadway_name": ["BROADWAY", "FDR DRIVE"],
                "from_street": ["W 125 ST", "E 96 ST"],
                "to_street": ["W 126 ST", "E 102 ST"],
                "route_label": ["BROADWAY (W 125 ST to W 126 ST)", "FDR DRIVE (E 96 ST to E 102 ST)"],
                "direction_count": [1, 2],
                "rows_in_case": [1, 2],
                "directions_involved": ["NB", "NB|SB"],
                "directions_involved_text": ["NB", "NB and SB"],
                "pair_pattern": ["one_sided_with_normal_counterpart", "paired_same_sign_low"],
                "pairing_status": ["counterpart_normal", "counterpart_anomalous"],
                "dfai": [0.2785, 0.0],
                "dfai_robust_zscore": [4.46, -0.67],
                "dfai_regime": ["directionally_skewed", "balanced"],
                "dfai_imbalance_threshold": [3.54, 3.54],
                "attribution_label": ["directional_candidate", "weather_like_candidate"],
                "attribution_family": ["directional", "weather_like"],
                "attribution_confidence": ["moderate", "high"],
                "attribution_basis": [
                    "one_sided_or_skewed_dfai_pattern",
                    "paired_same_sign_low_with_balanced_dfai",
                ],
                "peak_direction": ["NB", "NB"],
                "peak_anomaly_direction": ["high_volume", "low_volume"],
                "peak_anomaly_severity": ["critical", "severe"],
                "peak_residual": [284.6, -382.0],
                "peak_abs_residual": [284.6, 382.0],
                "total_abs_residual": [284.6, 779.1],
                "mean_abs_residual": [284.6, 389.55],
                "max_abs_residual_robust_zscore": [25.86, 11.07],
                "directional_evidence_rows": [1, 2],
                "case_rank_score": [27.0, 12.0],
                "direction_residual_summary": ["NB +284.6 vehicles", "NB -382.0 vehicles; SB -397.1 vehicles"],
            }
        )

        narrated = attach_case_narratives(cases)
        markdown = build_case_study_markdown(narrated, top_n_per_label=3)

        self.assertIn("directional candidate", narrated.loc[0, "case_narrative"])
        self.assertIn("weather-like candidate", narrated.loc[1, "case_narrative"])
        self.assertIn("Directional Candidates", markdown)
        self.assertIn("Weather-Like Candidates", markdown)


if __name__ == "__main__":
    unittest.main()

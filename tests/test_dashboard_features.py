from __future__ import annotations

import json
import unittest

import pandas as pd

from traffic_anomaly.features.dashboard import build_dashboard_payload, render_case_dashboard_html


class DashboardFeatureTests(unittest.TestCase):
    def test_build_dashboard_payload_summarizes_case_counts(self) -> None:
        cases = pd.DataFrame(
            {
                "case_id": ["c1", "c2", "c3"],
                "split": ["validation", "train", "test"],
                "ts_hour": pd.to_datetime(
                    ["2020-11-19 20:00:00", "2020-11-14 02:00:00", "2020-11-14 22:00:00"]
                ),
                "segment_id": [36803, 33255, 32932],
                "primary_borough": ["Manhattan", "Manhattan", "Brooklyn"],
                "route_label": ["YORK AVENUE", "AVENUE B", "3 AVENUE"],
                "directions_involved_text": ["NB", "NB and SB", "NB and SB"],
                "attribution_label": [
                    "directional_candidate",
                    "weather_like_candidate",
                    "demand_surge_candidate",
                ],
                "attribution_family": ["directional", "weather_like", "demand_surge"],
                "attribution_confidence": ["moderate", "high", "high"],
                "peak_direction": ["NB", "NB", "NB"],
                "peak_anomaly_direction": ["high_volume", "low_volume", "high_volume"],
                "peak_anomaly_severity": ["critical", "severe", "critical"],
                "peak_residual": [284.6, -382.0, 550.7],
                "total_abs_residual": [284.6, 779.1, 820.9],
                "max_abs_residual_robust_zscore": [25.86, 11.07, 12.91],
                "dfai": [0.279, 0.0, 0.273],
                "dfai_robust_zscore": [4.46, -0.67, 1.83],
                "dfai_regime": ["directionally_skewed", "balanced", "balanced"],
                "case_rank_score": [27.0, 11.7, 12.9],
                "case_title": ["Directional case", "Weather case", "Demand case"],
                "case_narrative": ["Directional narrative", "Weather narrative", "Demand narrative"],
            }
        )

        payload = build_dashboard_payload(cases)

        self.assertEqual(payload["summary"]["case_count"], 3)
        self.assertEqual(payload["summary"]["directional_case_count"], 1)
        self.assertEqual(payload["summary"]["weather_like_case_count"], 1)
        self.assertEqual(payload["summary"]["demand_surge_case_count"], 1)
        self.assertEqual(payload["summary"]["high_confidence_case_count"], 2)
        self.assertEqual(len(payload["records"]), 3)
        self.assertEqual(payload["filters"]["boroughs"], ["Brooklyn", "Manhattan"])

    def test_render_case_dashboard_html_embeds_expected_sections(self) -> None:
        payload = {
            "generated_at_utc": "2026-04-03T00:00:00+00:00",
            "summary": {
                "case_count": 1,
                "directional_case_count": 1,
                "weather_like_case_count": 0,
                "demand_surge_case_count": 0,
                "high_confidence_case_count": 0,
                "earliest_case_ts": "2020-11-19T20:00:00",
                "latest_case_ts": "2020-11-19T20:00:00",
                "by_label": [{"label": "directional_candidate", "count": 1}],
                "by_borough": [{"borough": "Manhattan", "count": 1}],
                "by_split": [{"split": "validation", "count": 1}],
                "by_confidence": [{"confidence": "moderate", "count": 1}],
            },
            "filters": {
                "boroughs": ["Manhattan"],
                "labels": ["directional_candidate"],
                "splits": ["validation"],
                "confidences": ["moderate"],
                "severities": ["critical"],
            },
            "records": [
                {
                    "case_id": "c1",
                    "split": "validation",
                    "ts_hour": "2020-11-19T20:00:00",
                    "date": "2020-11-19",
                    "hour": 20,
                    "segment_id": 36803,
                    "borough": "Manhattan",
                    "route_label": "YORK AVENUE",
                    "directions_involved_text": "NB",
                    "attribution_label": "directional_candidate",
                    "attribution_family": "directional",
                    "attribution_confidence": "moderate",
                    "peak_direction": "NB",
                    "peak_anomaly_direction": "high_volume",
                    "peak_anomaly_severity": "critical",
                    "peak_residual": 284.6,
                    "total_abs_residual": 284.6,
                    "residual_robust_zscore": 25.86,
                    "dfai": 0.279,
                    "dfai_robust_zscore": 4.46,
                    "dfai_regime": "directionally_skewed",
                    "case_rank_score": 27.0,
                    "case_title": "Directional case",
                    "case_narrative": "Directional narrative",
                }
            ],
        }

        html_doc = render_case_dashboard_html(payload)

        self.assertIn("Analyst Dashboard", html_doc)
        self.assertIn("Case Queue", html_doc)
        self.assertIn("Case Detail", html_doc)
        self.assertIn("Search Cases", html_doc)
        self.assertIn("dashboard-data", html_doc)
        self.assertIn(json.dumps(payload).replace("</", "<\\/"), html_doc)


if __name__ == "__main__":
    unittest.main()

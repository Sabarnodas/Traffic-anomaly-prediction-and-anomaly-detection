from __future__ import annotations

import unittest

import pandas as pd

from traffic_anomaly.features.graph import (
    build_complete_window_panel,
    build_graph_edges,
    build_graph_node_catalog,
    build_relaxed_window_panel,
    build_similarity_edges,
    enrich_window_edges,
    normalize_direction_label,
    select_best_complete_window,
    select_best_relaxed_window,
)


class GraphFeatureTests(unittest.TestCase):
    def test_normalize_direction_label_strips_suffixes(self) -> None:
        self.assertEqual(normalize_direction_label("NB-SER"), "NB")
        self.assertEqual(normalize_direction_label("SB - SER"), "SB")
        self.assertEqual(normalize_direction_label("WB-MR"), "WB")

    def test_select_best_complete_window_prefers_more_complete_nodes(self) -> None:
        hours = []
        for day in pd.date_range("2025-01-01", periods=7, freq="D"):
            for hour in range(24):
                hours.append((1, "NB", day + pd.Timedelta(hours=hour)))
                hours.append((2, "NB", day + pd.Timedelta(hours=hour)))
        for day in pd.date_range("2025-02-01", periods=9, freq="D"):
            for hour in range(24):
                hours.append((3, "NB", day + pd.Timedelta(hours=hour)))
                hours.append((4, "NB", day + pd.Timedelta(hours=hour)))
                hours.append((5, "NB", day + pd.Timedelta(hours=hour)))
        traffic = pd.DataFrame(hours, columns=["segment_id", "direction", "ts_hour"])

        window = select_best_complete_window(traffic, min_days=7)

        self.assertEqual(window.start_date, "2025-02-01")
        self.assertEqual(window.days, 9)
        self.assertEqual(window.complete_node_count, 3)

    def test_build_graph_edges_and_panel(self) -> None:
        timestamps = pd.date_range("2025-01-01", periods=24, freq="h")
        traffic = pd.DataFrame(
            {
                "segment_id": [10] * 24 + [10] * 24 + [11] * 24 + [11] * 24,
                "direction": ["NB"] * 24 + ["SB"] * 24 + ["NB"] * 24 + ["SB"] * 24,
                "ts_hour": list(timestamps) * 4,
                "volume": list(range(24)) + list(range(24)) + list(range(24)) + list(range(24)),
            }
        )
        registry = pd.DataFrame(
            {
                "segment_id": [10, 11],
                "roadway_name": ["A", "B"],
                "from_street": ["X", "Y"],
                "to_street": ["Y", "Z"],
                "lion_match": [True, True],
                "node_id_from": ["n1", "n2"],
                "node_id_to": ["n2", "n3"],
                "left_borough_name": ["Queens", "Queens"],
                "right_borough_name": ["Queens", "Queens"],
                "number_travel_lanes": [2, 2],
                "number_total_lanes": [3, 3],
                "posted_speed": [25, 25],
                "shape_length": [100.0, 120.0],
            }
        )

        nodes = build_graph_node_catalog(traffic, registry)
        edges = build_graph_edges(nodes)
        window = select_best_complete_window(traffic[["segment_id", "direction", "ts_hour"]], min_days=1)
        selected_nodes, panel = build_complete_window_panel(traffic, nodes, window)

        self.assertGreater(len(edges), len(nodes))
        self.assertEqual(len(selected_nodes), 4)
        self.assertEqual(len(panel), 24)

    def test_relaxed_window_panel_imputes_and_tracks_mask(self) -> None:
        timestamps = pd.date_range("2025-01-01", periods=48, freq="h")
        traffic = pd.DataFrame(
            {
                "segment_id": [10] * 48 + [11] * 24,
                "direction": ["NB"] * 48 + ["NB"] * 24,
                "ts_hour": list(timestamps) + list(timestamps[:24]),
                "volume": list(range(48)) + list(range(24)),
            }
        )
        registry = pd.DataFrame(
            {
                "segment_id": [10, 11],
                "roadway_name": ["Main", "Main"],
                "from_street": ["A", "B"],
                "to_street": ["B", "C"],
                "lion_match": [True, True],
                "node_id_from": ["n1", "n2"],
                "node_id_to": ["n2", "n3"],
                "left_borough_name": ["Queens", "Queens"],
                "right_borough_name": ["Queens", "Queens"],
                "number_travel_lanes": [2, 2],
                "number_total_lanes": [3, 3],
                "posted_speed": [25, 25],
                "shape_length": [100.0, 100.0],
            }
        )

        nodes = build_graph_node_catalog(traffic, registry)
        window = select_best_relaxed_window(traffic[["segment_id", "direction", "ts_hour"]], min_days=2, min_presence_ratio=0.5)
        selected_nodes, panel, mask = build_relaxed_window_panel(
            traffic,
            nodes,
            window,
            min_presence_ratio=0.5,
        )

        self.assertEqual(len(selected_nodes), 2)
        self.assertFalse(panel.drop(columns=["ts_hour"]).isna().any().any())
        self.assertTrue((mask.drop(columns=["ts_hour"]).to_numpy() <= 1).all())
        self.assertTrue((mask.drop(columns=["ts_hour"]).to_numpy() >= 0).all())

    def test_enrich_window_edges_adds_topology(self) -> None:
        selected_nodes = pd.DataFrame(
            {
                "window_node_index": [0, 1, 2],
                "node_index": [0, 1, 2],
                "segment_id": [10, 11, 12],
                "direction": ["NB", "NB", "NB"],
                "normalized_direction": ["NB", "NB", "NB"],
                "roadway_name": ["Main", "Main", "Main"],
                "from_street": ["A", "B", "C"],
                "to_street": ["B", "C", "D"],
                "primary_borough": ["Queens", "Queens", "Queens"],
            }
        )
        base_edges = pd.DataFrame(
            {
                "src_window_node_index": [0, 1, 1, 2],
                "dst_window_node_index": [1, 0, 2, 1],
                "weight": [1.0, 1.0, 1.0, 1.0],
                "edge_type": ["shared_endpoint", "shared_endpoint", "shared_endpoint", "shared_endpoint"],
            }
        )

        enriched = enrich_window_edges(base_edges, selected_nodes)

        self.assertTrue((enriched["edge_type"] == "two_hop_topology").any())

    def test_build_similarity_edges_uses_high_corr_pairs(self) -> None:
        panel = pd.DataFrame(
            {
                "ts_hour": pd.date_range("2025-01-01", periods=6, freq="h"),
                "node_0": [1, 2, 3, 4, 5, 6],
                "node_1": [2, 4, 6, 8, 10, 12],
                "node_2": [6, 5, 4, 3, 2, 1],
            }
        )

        edges = build_similarity_edges(panel, train_ratio=1.0, corr_threshold=0.95, top_k=1)

        self.assertTrue((edges["edge_type"] == "training_similarity").any())
        self.assertTrue(((edges["src_window_node_index"] == 0) & (edges["dst_window_node_index"] == 1)).any())


if __name__ == "__main__":
    unittest.main()

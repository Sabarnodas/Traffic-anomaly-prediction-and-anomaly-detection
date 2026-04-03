from __future__ import annotations

import unittest

import torch

from traffic_anomaly.models.dcrnn import DCRNNForecast, build_random_walk_supports


class DCRNNModelTests(unittest.TestCase):
    def test_build_random_walk_supports_shapes(self) -> None:
        edge_index = torch.tensor([[0, 1, 1], [0, 0, 1]], dtype=torch.long)
        edge_weight = torch.tensor([1.0, 0.5, 1.0], dtype=torch.float32)

        forward, backward = build_random_walk_supports(edge_index, edge_weight, num_nodes=2)

        self.assertEqual(tuple(forward.shape), (2, 2))
        self.assertEqual(tuple(backward.shape), (2, 2))
        self.assertTrue(torch.all(forward.sum(dim=1) > 0))

    def test_dcrnn_forecast_output_shape(self) -> None:
        model = DCRNNForecast(input_dim=1, hidden_dim=8, max_diffusion_step=2)
        x = torch.randn(4, 12, 3, 1)
        edge_index = torch.tensor([[0, 1, 2, 1], [1, 0, 1, 2]], dtype=torch.long)
        edge_weight = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
        forward, backward = build_random_walk_supports(edge_index, edge_weight, num_nodes=3)

        out = model(x, forward, backward)

        self.assertEqual(tuple(out.shape), (4, 3))


if __name__ == "__main__":
    unittest.main()

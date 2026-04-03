from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import ChebConv


def _batch_edge_index(edge_index: torch.Tensor, num_nodes: int, batch_size: int) -> torch.Tensor:
    offsets = torch.arange(batch_size, device=edge_index.device).repeat_interleave(edge_index.shape[1]) * num_nodes
    return edge_index.repeat(1, batch_size) + offsets.unsqueeze(0)


def _batch_edge_weight(edge_weight: torch.Tensor, batch_size: int) -> torch.Tensor:
    return edge_weight.repeat(batch_size)


class STGCNBlock(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3, cheb_k: int = 3) -> None:
        super().__init__()
        self.temporal = nn.Conv2d(
            in_channels,
            hidden_channels,
            kernel_size=(1, kernel_size),
            padding=(0, kernel_size // 2),
        )
        self.graph_conv = ChebConv(hidden_channels, hidden_channels, K=cheb_k)
        self.norm = nn.LayerNorm(hidden_channels)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        # x: [B, T, N, F]
        batch_size, _, num_nodes, _ = x.shape
        x = x.permute(0, 3, 2, 1)  # [B, F, N, T]
        x = self.temporal(x)
        x = x.permute(0, 3, 2, 1)  # [B, T, N, H]

        batched_edge_index = _batch_edge_index(edge_index, num_nodes, batch_size)
        batched_edge_weight = _batch_edge_weight(edge_weight, batch_size)

        outputs = []
        for t in range(x.shape[1]):
            xt = x[:, t, :, :].reshape(batch_size * num_nodes, -1)
            out = self.graph_conv(xt, batched_edge_index, batched_edge_weight)
            out = out.reshape(batch_size, num_nodes, -1)
            outputs.append(out)
        x = torch.stack(outputs, dim=1)
        x = self.norm(x)
        return self.activation(x)


class STGCNForecast(nn.Module):
    def __init__(self, input_features: int = 1, hidden_channels: int = 32, kernel_size: int = 3) -> None:
        super().__init__()
        self.block1 = STGCNBlock(input_features, hidden_channels, kernel_size=kernel_size)
        self.block2 = STGCNBlock(hidden_channels, hidden_channels, kernel_size=kernel_size)
        self.readout = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, 1),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        x = self.block1(x, edge_index, edge_weight)
        x = self.block2(x, edge_index, edge_weight)
        x = x[:, -1, :, :]
        return self.readout(x).squeeze(-1)

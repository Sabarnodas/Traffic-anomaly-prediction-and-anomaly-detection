from __future__ import annotations

import torch
from torch import nn


def build_random_walk_supports(
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    num_nodes: int,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_device = device or edge_index.device
    adjacency = torch.zeros((num_nodes, num_nodes), dtype=torch.float32, device=target_device)
    adjacency[edge_index[0], edge_index[1]] = edge_weight.to(target_device)

    row_sum = adjacency.sum(dim=1, keepdim=True).clamp_min(1e-6)
    forward = adjacency / row_sum

    reverse_adjacency = adjacency.transpose(0, 1)
    reverse_row_sum = reverse_adjacency.sum(dim=1, keepdim=True).clamp_min(1e-6)
    backward = reverse_adjacency / reverse_row_sum
    return forward, backward


class DiffusionGraphConv(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, max_diffusion_step: int = 2) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.max_diffusion_step = max_diffusion_step
        support_count = 1 + 2 * max_diffusion_step
        self.proj = nn.Linear(input_dim * support_count, output_dim)

    def forward(
        self,
        inputs: torch.Tensor,
        forward_support: torch.Tensor,
        backward_support: torch.Tensor,
    ) -> torch.Tensor:
        signals = [inputs]
        for support in (forward_support, backward_support):
            propagated = inputs
            for _ in range(self.max_diffusion_step):
                propagated = torch.einsum("ij,bjf->bif", support, propagated)
                signals.append(propagated)
        stacked = torch.cat(signals, dim=-1)
        return self.proj(stacked)


class DCRNNCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, max_diffusion_step: int = 2) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        merged_dim = input_dim + hidden_dim
        self.gate_conv = DiffusionGraphConv(merged_dim, hidden_dim * 2, max_diffusion_step=max_diffusion_step)
        self.candidate_conv = DiffusionGraphConv(merged_dim, hidden_dim, max_diffusion_step=max_diffusion_step)

    def forward(
        self,
        inputs: torch.Tensor,
        hidden_state: torch.Tensor,
        forward_support: torch.Tensor,
        backward_support: torch.Tensor,
    ) -> torch.Tensor:
        merged = torch.cat([inputs, hidden_state], dim=-1)
        gates = torch.sigmoid(self.gate_conv(merged, forward_support, backward_support))
        reset_gate, update_gate = torch.chunk(gates, chunks=2, dim=-1)
        candidate_inputs = torch.cat([inputs, reset_gate * hidden_state], dim=-1)
        candidate = torch.tanh(self.candidate_conv(candidate_inputs, forward_support, backward_support))
        return update_gate * hidden_state + (1.0 - update_gate) * candidate


class DCRNNForecast(nn.Module):
    def __init__(self, input_dim: int = 1, hidden_dim: int = 32, max_diffusion_step: int = 2) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cell = DCRNNCell(input_dim, hidden_dim, max_diffusion_step=max_diffusion_step)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        forward_support: torch.Tensor,
        backward_support: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, num_nodes, _ = x.shape
        hidden = torch.zeros((batch_size, num_nodes, self.hidden_dim), dtype=x.dtype, device=x.device)
        for t in range(x.shape[1]):
            hidden = self.cell(x[:, t, :, :], hidden, forward_support, backward_support)
        return self.readout(hidden).squeeze(-1)

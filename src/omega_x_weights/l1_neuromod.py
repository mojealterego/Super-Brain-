"""PyTorch implementation of the PDF-defined L1 neuromodulator controller."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .l1_layout import L1Layout


class L1ModuleError(ValueError):
    """Raised when L1 inputs or the constructed tensor map are invalid."""


class NeuromodulatorController(nn.Module):
    """Four-channel DA/NE/ACh/5-HT controller with per-layer low-rank FiLM."""

    def __init__(
        self,
        d_model: int = 4096,
        n_layers: int = 48,
        rank: int = 16,
        device: str | torch.device | None = "meta",
    ) -> None:
        super().__init__()
        for value, name in ((d_model, "d_model"), (n_layers, "n_layers"), (rank, "rank")):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise L1ModuleError(f"{name} must be a positive integer")
        hidden_dim = max(64, d_model // 8)
        self.d_model = d_model
        self.n_layers = n_layers
        self.rank = rank
        self.hidden_dim = hidden_dim
        self.trunk = nn.Sequential(
            nn.Linear(d_model + 2, hidden_dim, device=device),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4, device=device),
        )
        self.a_film = nn.ModuleList(
            [nn.Linear(d_model, rank, bias=False, device=device) for _ in range(n_layers)]
        )
        self.b_film = nn.ModuleList(
            [nn.Linear(rank, d_model, bias=False, device=device) for _ in range(n_layers)]
        )
        self.g_film = nn.ModuleList(
            [nn.Linear(4, rank, bias=False, device=device) for _ in range(n_layers)]
        )

    def compute_state(
        self,
        pooled: torch.Tensor,
        entropy: torch.Tensor,
        surprise: torch.Tensor,
    ) -> torch.Tensor:
        if pooled.ndim != 2 or pooled.shape[-1] != self.d_model:
            raise L1ModuleError(f"pooled must have shape [batch, {self.d_model}]")
        batch = pooled.shape[0]
        if entropy.shape not in {(batch,), (batch, 1)}:
            raise L1ModuleError("entropy must have shape [batch] or [batch, 1]")
        if surprise.shape not in {(batch,), (batch, 1)}:
            raise L1ModuleError("surprise must have shape [batch] or [batch, 1]")
        features = torch.cat(
            [pooled, entropy.reshape(batch, 1), surprise.reshape(batch, 1)],
            dim=-1,
        )
        return torch.sigmoid(self.trunk(features))

    def modulate(
        self,
        inputs: torch.Tensor,
        state: torch.Tensor,
        layer_idx: int,
    ) -> torch.Tensor:
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int):
            raise L1ModuleError("layer_idx must be an integer")
        if not 0 <= layer_idx < self.n_layers:
            raise L1ModuleError(f"layer_idx {layer_idx} is outside [0, {self.n_layers})")
        if inputs.ndim not in (2, 3) or inputs.shape[-1] != self.d_model:
            raise L1ModuleError(
                f"inputs must have shape [batch, {self.d_model}] or [batch, seq, {self.d_model}]"
            )
        if state.ndim != 2 or state.shape != (inputs.shape[0], 4):
            raise L1ModuleError("state must have shape [batch, 4]")
        gate = torch.tanh(self.g_film[layer_idx](state))
        low_rank = self.a_film[layer_idx](inputs)
        if inputs.ndim == 3:
            gate = gate.unsqueeze(1)
        return inputs + self.b_film[layer_idx](low_rank * gate)

    def forward(
        self,
        inputs: torch.Tensor,
        pooled: torch.Tensor,
        entropy: torch.Tensor,
        surprise: torch.Tensor,
        layer_idx: int,
    ) -> torch.Tensor:
        state = self.compute_state(pooled, entropy, surprise)
        return self.modulate(inputs, state, layer_idx)


class L1Neuromodulator(nn.Module):
    """Namespaced wrapper whose state_dict keys match the OMEGA-X model prefix."""

    def __init__(
        self,
        d_model: int = 4096,
        n_layers: int = 48,
        rank: int = 16,
        device: str | torch.device | None = "meta",
    ) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.add_module(
            "l1_neuromod",
            NeuromodulatorController(d_model, n_layers, rank, device=device),
        )

    @property
    def controller(self) -> NeuromodulatorController:
        return self.model.l1_neuromod

    def compute_state(
        self,
        pooled: torch.Tensor,
        entropy: torch.Tensor,
        surprise: torch.Tensor,
    ) -> torch.Tensor:
        return self.controller.compute_state(pooled, entropy, surprise)

    def modulate(
        self,
        inputs: torch.Tensor,
        state: torch.Tensor,
        layer_idx: int,
    ) -> torch.Tensor:
        return self.controller.modulate(inputs, state, layer_idx)

    def validate_state_layout(self, layout: L1Layout) -> dict[str, Any]:
        expected = {item.name: item for item in layout.tensors}
        observed = self.state_dict()
        if set(observed) != set(expected):
            missing = sorted(set(expected) - set(observed))
            extra = sorted(set(observed) - set(expected))
            raise L1ModuleError(f"state_dict key mismatch; missing={missing}, extra={extra}")
        for name, tensor in observed.items():
            spec = expected[name]
            if tuple(tensor.shape) != spec.shape:
                raise L1ModuleError(f"{name}: state shape {tuple(tensor.shape)} != {spec.shape}")
            if tensor.dtype != torch.float32:
                raise L1ModuleError(f"{name}: expected torch.float32, got {tensor.dtype}")
        return {
            "tensor_count": len(observed),
            "parameter_count": sum(t.numel() for t in observed.values()),
            "all_fp32": all(t.dtype == torch.float32 for t in observed.values()),
            "all_meta": all(t.is_meta for t in observed.values()),
            "status": "STATE_LAYOUT_VALIDATED",
        }


def build_l1_neuromodulator(
    layout: L1Layout,
    device: str | torch.device | None = "meta",
) -> L1Neuromodulator:
    model = L1Neuromodulator(
        d_model=layout.d_model,
        n_layers=layout.n_layers,
        rank=layout.rank,
        device=device,
    )
    model.validate_state_layout(layout)
    return model

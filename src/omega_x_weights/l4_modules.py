"""PyTorch L4 expert banks matching the PDF-derived Safetensors state layout.

The default device is 'meta': construction allocates shapes but no weight storage.
Materialized weights must be loaded from the generated Safetensors shards.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - optional runtime dependency
    raise ImportError(
        "OMEGA-X L4 modules require the optional 'model' extra: pip install .[model]"
    ) from exc

from .l4_layout import L4Layout, TensorLayoutError


class L4ModuleError(ValueError):
    """Invalid L4 topology, route or state-dict contract."""


class BalancedDaleLinear(nn.Module):
    """Signed E/I output projection with a row-balanced Dale constraint."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        excitatory_features: int,
        inhibitory_features: int,
        *,
        device: str | torch.device = "meta",
    ) -> None:
        super().__init__()
        for name, value in (
            ("in_features", in_features),
            ("out_features", out_features),
            ("excitatory_features", excitatory_features),
            ("inhibitory_features", inhibitory_features),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise L4ModuleError(f"{name} must be a positive integer")
        if excitatory_features + inhibitory_features != in_features:
            raise L4ModuleError("E/I feature counts must sum to in_features")
        self.in_features = in_features
        self.out_features = out_features
        self.excitatory_features = excitatory_features
        self.inhibitory_features = inhibitory_features
        self.log_w_e = nn.Parameter(torch.empty(
            (out_features, excitatory_features), dtype=torch.float32, device=device
        ))
        self.log_w_i = nn.Parameter(torch.empty(
            (out_features, inhibitory_features), dtype=torch.float32, device=device
        ))
        self.register_buffer(
            "scale_guard", torch.ones((), dtype=torch.float32, device=device)
        )

    def balanced_weight(self) -> Tensor:
        if self.log_w_e.is_meta or self.log_w_i.is_meta:
            raise L4ModuleError(
                "Dale projection is on meta device; load initialized Safetensors before inference"
            )
        w_e = torch.exp(torch.clamp(self.log_w_e, min=-12.0, max=3.0))
        w_i_raw = torch.exp(torch.clamp(self.log_w_i, min=-12.0, max=3.0))
        positive_sum = w_e.sum(dim=1, keepdim=True)
        inhibitory_sum = w_i_raw.sum(dim=1, keepdim=True).clamp_min(1e-12)
        row_balance = positive_sum / inhibitory_sum
        w_i = w_i_raw * row_balance
        return torch.cat((w_e, -w_i), dim=1) * self.scale_guard

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.shape[-1] != self.in_features:
            raise L4ModuleError(
                f"expected final input dimension {self.in_features}, got {inputs.shape[-1]}"
            )
        weight = self.balanced_weight().to(dtype=inputs.dtype)
        return F.linear(inputs, weight, bias=None)


class DendriticL23Expert(nn.Module):
    """Human L2/3 BAC+dCaAP-style expert with a Dale-constrained soma."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        excitatory_dim: int,
        inhibitory_dim: int,
        *,
        device: str | torch.device = "meta",
        master_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.w_basal = nn.Linear(
            d_model, hidden_dim, bias=False, device=device, dtype=master_dtype
        )
        self.w_apical = nn.Linear(
            d_model, hidden_dim, bias=False, device=device, dtype=master_dtype
        )
        self.raw_theta = nn.Parameter(torch.empty(hidden_dim, dtype=torch.float32, device=device))
        self.raw_width = nn.Parameter(torch.empty(hidden_dim, dtype=torch.float32, device=device))
        self.gamma_aa = nn.Parameter(torch.empty(hidden_dim, dtype=torch.float32, device=device))
        self.gamma_dcaap = nn.Parameter(torch.empty(hidden_dim, dtype=torch.float32, device=device))
        self.w_soma_dale = BalancedDaleLinear(
            hidden_dim, d_model, excitatory_dim, inhibitory_dim, device=device
        )

    def forward(self, basal: Tensor, apical: Tensor) -> Tensor:
        if basal.shape != apical.shape:
            raise L4ModuleError("basal and apical streams must have identical shapes")
        hb = self.w_basal(basal)
        ha = self.w_apical(apical)
        threshold = F.softplus(self.raw_theta)
        width = F.softplus(self.raw_width) + 0.15
        dcaap_argument = (hb.float() + ha.float() - threshold) / width
        dcaap = 1.0 - torch.tanh(dcaap_argument).square()
        dendritic = (
            F.silu(hb.float()) * (1.0 + self.gamma_aa * torch.sigmoid(ha.float()))
            + self.gamma_dcaap * dcaap
        )
        return self.w_soma_dale(dendritic.to(dtype=basal.dtype))


class PeripheralSwiGLUExpert(nn.Module):
    """Peripheral expert: unsigned SwiGLU inputs and signed Dale output."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        excitatory_dim: int,
        inhibitory_dim: int,
        *,
        device: str | torch.device = "meta",
        master_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.w1 = nn.Linear(
            d_model, hidden_dim, bias=False, device=device, dtype=master_dtype
        )
        self.w3 = nn.Linear(
            d_model, hidden_dim, bias=False, device=device, dtype=master_dtype
        )
        self.w2_Dale = BalancedDaleLinear(
            hidden_dim, d_model, excitatory_dim, inhibitory_dim, device=device
        )

    def forward(self, inputs: Tensor) -> Tensor:
        hidden = F.silu(self.w1(inputs)) * self.w3(inputs)
        return self.w2_Dale(hidden)


class _ExpertGroup(nn.Module):
    def __init__(self, experts: Iterable[nn.Module]) -> None:
        super().__init__()
        self.experts = nn.ModuleList(list(experts))


class L4ExpertBanks(nn.Module):
    """64 expert banks with checkpoint-compatible state_dict names.

    A caller/router selects expert indices; this class does not invent an
    unverified routing aggregation policy.
    """

    def __init__(
        self,
        layout: L4Layout,
        *,
        device: str | torch.device = "meta",
        master_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        topology = layout.topology
        d_model = layout.d_model
        hidden = layout.hidden_dim
        e_dim = layout.excitatory_dim
        i_dim = layout.inhibitory_dim
        self.layout = layout
        self.model = nn.Module()
        self.model.l4b_rich_club = _ExpertGroup(
            DendriticL23Expert(d_model, hidden, e_dim, i_dim, device=device, master_dtype=master_dtype)
            for _ in range(topology.rich_club_shared)
        )
        self.model.l4c_fpn_dmn = _ExpertGroup(
            DendriticL23Expert(d_model, hidden, e_dim, i_dim, device=device, master_dtype=master_dtype)
            for _ in range(topology.fpn_experts + topology.dmn_experts)
        )
        self.model.l4d_periph = _ExpertGroup(
            PeripheralSwiGLUExpert(d_model, hidden, e_dim, i_dim, device=device, master_dtype=master_dtype)
            for _ in range(topology.peripheral_experts)
        )

    @staticmethod
    def _indices(indices: Iterable[int] | None, count: int, field: str) -> tuple[int, ...]:
        selected = tuple(range(count)) if indices is None else tuple(indices)
        if not selected:
            raise L4ModuleError(f"{field} must select at least one expert")
        if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < count for i in selected):
            raise L4ModuleError(f"{field} contains an out-of-range expert index")
        if len(set(selected)) != len(selected):
            raise L4ModuleError(f"{field} contains duplicate expert indices")
        return selected

    def run_rich_club(
        self, basal: Tensor, apical: Tensor, indices: Iterable[int] | None = None
    ) -> tuple[Tensor, ...]:
        experts = self.model.l4b_rich_club.experts
        selected = self._indices(indices, len(experts), "rich_club")
        return tuple(experts[index](basal, apical) for index in selected)

    def run_fpn(
        self, basal: Tensor, apical: Tensor, indices: Iterable[int] | None = None
    ) -> tuple[Tensor, ...]:
        count = self.layout.topology.fpn_experts
        experts = self.model.l4c_fpn_dmn.experts
        selected = self._indices(indices, count, "fpn")
        return tuple(experts[index](basal, apical) for index in selected)

    def run_dmn(
        self, basal: Tensor, apical: Tensor, indices: Iterable[int] | None = None
    ) -> tuple[Tensor, ...]:
        count = self.layout.topology.dmn_experts
        experts = self.model.l4c_fpn_dmn.experts
        selected = self._indices(indices, count, "dmn")
        offset = self.layout.topology.fpn_experts
        return tuple(experts[offset + index](basal, apical) for index in selected)

    def run_peripheral(
        self, inputs: Tensor, indices: Iterable[int] | None = None
    ) -> tuple[Tensor, ...]:
        experts = self.model.l4d_periph.experts
        selected = self._indices(indices, len(experts), "peripheral")
        return tuple(experts[index](inputs) for index in selected)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def state_tensor_count(self) -> int:
        return len(self.state_dict())

    def validate_state_layout(self) -> dict[str, int]:
        state = self.state_dict()
        expected = {tensor.name: tensor for tensor in self.layout.tensors}
        if set(state) != set(expected):
            missing = sorted(set(expected) - set(state))
            extra = sorted(set(state) - set(expected))
            raise L4ModuleError(f"state_dict/layout key mismatch; missing={missing[:5]}, extra={extra[:5]}")
        dtype_map = {"BF16": torch.bfloat16, "F32": torch.float32}
        for name, tensor in state.items():
            spec = expected[name]
            if tuple(tensor.shape) != spec.shape:
                raise L4ModuleError(f"{name}: shape {tuple(tensor.shape)} != {spec.shape}")
            if tensor.dtype != dtype_map[spec.dtype]:
                raise L4ModuleError(f"{name}: dtype {tensor.dtype} != {dtype_map[spec.dtype]}")
        parameter_count = self.parameter_count()
        if parameter_count != self.layout.total_parameters:
            raise L4ModuleError(
                f"module parameters {parameter_count} != manifest {self.layout.total_parameters}"
            )
        return {
            "parameter_count": parameter_count,
            "state_tensor_count": len(state),
            "buffer_count": sum(1 for spec in self.layout.tensors if not spec.counts_parameters),
        }


def build_l4_expert_banks(
    layout: L4Layout,
    *,
    device: str | torch.device = "meta",
    master_dtype: torch.dtype = torch.bfloat16,
) -> L4ExpertBanks:
    """Construct the L4 state layout without allocating full OX-Ultra weights."""
    if master_dtype not in (torch.bfloat16, torch.float32):
        raise L4ModuleError("master_dtype must be bfloat16 or float32")
    return L4ExpertBanks(layout, device=device, master_dtype=master_dtype)

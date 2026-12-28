"""48-layer OX-Ultra L4 expert banks with explicit Dale spectral guards.

All 48 layers are represented as separate module groups. Construction on the
meta device creates the complete state_dict contract without allocating weights.
"""
from __future__ import annotations

from collections.abc import Iterable
import math
from typing import Any

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - optional runtime dependency
    raise ImportError(
        "OMEGA-X L4 modules require the optional model extra: install .[model]"
    ) from exc

from .l4_layout import L4Layout


class L4ModuleError(ValueError):
    """Invalid L4 topology, route or state-dict contract."""


class BalancedDaleLinear(nn.Module):
    """Row-balanced E/I projection with a calibrated spectral scale guard."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        excitatory_features: int,
        inhibitory_features: int,
        *,
        target_rho: float = 0.975,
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
        if isinstance(target_rho, bool) or not isinstance(target_rho, (int, float)):
            raise L4ModuleError("target_rho must be numeric")
        if not math.isfinite(float(target_rho)) or target_rho <= 0:
            raise L4ModuleError("target_rho must be finite and positive")

        self.in_features = in_features
        self.out_features = out_features
        self.excitatory_features = excitatory_features
        self.inhibitory_features = inhibitory_features
        self.target_rho = float(target_rho)
        self._spectral_guard_calibrated = False
        self.register_load_state_dict_post_hook(self._reset_calibration_after_load)
        self.log_w_e = nn.Parameter(torch.empty(
            (out_features, excitatory_features), dtype=torch.float32, device=device
        ))
        self.log_w_i = nn.Parameter(torch.empty(
            (out_features, inhibitory_features), dtype=torch.float32, device=device
        ))
        self.register_buffer(
            "scale_guard", torch.ones((), dtype=torch.float32, device=device)
        )

    @staticmethod
    def _reset_calibration_after_load(module: nn.Module, incompatible_keys: Any) -> None:
        del incompatible_keys
        module._spectral_guard_calibrated = False

    def unscaled_weight(self) -> Tensor:
        if self.log_w_e.is_meta or self.log_w_i.is_meta:
            raise L4ModuleError("Dale projection is meta; load initialized weights before inference")
        w_e = torch.exp(torch.clamp(self.log_w_e, min=-12.0, max=3.0))
        w_i_raw = torch.exp(torch.clamp(self.log_w_i, min=-12.0, max=3.0))
        positive_sum = w_e.sum(dim=1, keepdim=True)
        inhibitory_sum = w_i_raw.sum(dim=1, keepdim=True).clamp_min(1e-8)
        row_balance = positive_sum / inhibitory_sum
        return torch.cat((w_e, -(w_i_raw * row_balance)), dim=1)

    def balanced_weight(self) -> Tensor:
        if not self._spectral_guard_calibrated:
            raise L4ModuleError(
                "Dale spectral guard is not calibrated; run calibrate_spectral_guard after loading weights"
            )
        if self.scale_guard.is_meta:
            raise L4ModuleError("Dale scale_guard is meta; load initialized weights before inference")
        return self.unscaled_weight() * self.scale_guard

    @torch.no_grad()
    def calibrate_spectral_guard(self, seed: int = 0, n_iters: int = 12) -> float:
        """Calibrate scale_guard using the source's power iteration for rectangular weights."""
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise L4ModuleError("seed must be a non-negative integer")
        if isinstance(n_iters, bool) or not isinstance(n_iters, int) or n_iters <= 0:
            raise L4ModuleError("n_iters must be a positive integer")
        weight = self.unscaled_weight().float()
        if weight.shape[0] == weight.shape[1] and weight.shape[0] <= 512:
            estimate = torch.linalg.eigvals(weight).abs().max().real
        else:
            generator = torch.Generator(device=weight.device)
            generator.manual_seed(seed)
            vector = torch.randn(
                weight.shape[1], generator=generator, device=weight.device, dtype=torch.float32
            )
            vector = F.normalize(vector, dim=0)
            left = torch.zeros(weight.shape[0], device=weight.device, dtype=torch.float32)
            for _ in range(n_iters):
                left = F.normalize(weight @ vector, dim=0)
                vector = F.normalize(weight.T @ left, dim=0)
            estimate = torch.abs(left @ (weight @ vector))
        value = float(estimate.item())
        if not math.isfinite(value) or value <= 1e-8:
            raise L4ModuleError("spectral guard calibration produced an invalid norm")
        self.scale_guard.fill_(self.target_rho / value)
        self._spectral_guard_calibrated = True
        return value * float(self.scale_guard.item())

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim < 1 or inputs.shape[-1] != self.in_features:
            raise L4ModuleError(
                f"expected final input dimension {self.in_features}, got {inputs.shape[-1] if inputs.ndim else 'scalar'}"
            )
        output_dtype = inputs.dtype
        weight = self.balanced_weight()
        return F.linear(inputs.to(torch.float32), weight).to(output_dtype)


class DendriticL23Expert(nn.Module):
    """Human L2/3 BAC apical-amplification and softplus-dCaAP expert."""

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
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.w_basal = nn.Linear(
            d_model, hidden_dim, bias=False, device=device, dtype=master_dtype
        )
        self.w_apical = nn.Linear(
            d_model, hidden_dim, bias=False, device=device, dtype=master_dtype
        )
        if torch.device(device).type != "meta":
            nn.init.normal_(self.w_basal.weight, mean=0.0, std=1.0 / math.sqrt(d_model))
            nn.init.normal_(self.w_apical.weight, mean=0.0, std=1.0 / math.sqrt(d_model))
        self.raw_theta = nn.Parameter(torch.full((hidden_dim,), 0.95, dtype=torch.float32, device=device))
        self.raw_width = nn.Parameter(torch.full((hidden_dim,), -0.20, dtype=torch.float32, device=device))
        self.gamma_aa = nn.Parameter(torch.full((hidden_dim,), 0.60, dtype=torch.float32, device=device))
        self.gamma_dcaap = nn.Parameter(torch.full((hidden_dim,), 0.40, dtype=torch.float32, device=device))
        target_rho = 1.0 / max(1.0, hidden_dim / d_model)
        self.w_soma_dale = BalancedDaleLinear(
            hidden_dim,
            d_model,
            excitatory_dim,
            inhibitory_dim,
            target_rho=target_rho,
            device=device,
        )

    def forward(self, x_basal: Tensor, x_apical: Tensor) -> Tensor:
        if x_basal.shape != x_apical.shape:
            raise L4ModuleError("basal and apical inputs must have identical shapes")
        if x_basal.ndim < 1 or x_basal.shape[-1] != self.d_model:
            raise L4ModuleError(f"basal/apical final dimension must be {self.d_model}")
        output_dtype = x_basal.dtype
        hb = self.w_basal(x_basal.to(self.w_basal.weight.dtype)).float()
        ha = self.w_apical(x_apical.to(self.w_apical.weight.dtype)).float()
        z_aa = F.silu(hb) * (1.0 + self.gamma_aa * torch.sigmoid(ha))
        s = (hb + ha - F.softplus(self.raw_theta)) / (F.softplus(self.raw_width) + 0.15)
        z_dc = self.gamma_dcaap * (1.0 - torch.tanh(s).pow(2))
        return self.w_soma_dale(z_aa + z_dc).to(output_dtype)


class PeripheralSwiGLUExpert(nn.Module):
    """Unsigned peripheral SwiGLU with a separate Dale-constrained output matrix."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        excitatory_dim: int,
        inhibitory_dim: int,
        *,
        device: str | torch.device = "meta",
        master_dtype: torch.dtype = torch.bfloat16,
        dale_target_rho: float = 0.975,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.w1 = nn.Linear(
            d_model, hidden_dim, bias=False, device=device, dtype=master_dtype
        )
        self.w3 = nn.Linear(
            d_model, hidden_dim, bias=False, device=device, dtype=master_dtype
        )
        self.w2_Dale = BalancedDaleLinear(
            hidden_dim,
            d_model,
            excitatory_dim,
            inhibitory_dim,
            target_rho=dale_target_rho,
            device=device,
        )

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim < 1 or inputs.shape[-1] != self.d_model:
            raise L4ModuleError(f"peripheral final input dimension must be {self.d_model}")
        if not inputs.is_meta and torch.any(inputs < 0).item():
            raise L4ModuleError("peripheral SwiGLU accepts unsigned non-negative inputs only")
        output_dtype = inputs.dtype
        values = inputs.to(self.w1.weight.dtype)
        hidden = F.silu(self.w1(values)) * self.w3(values)
        return self.w2_Dale(hidden.float()).to(output_dtype)


class _ExpertLayer(nn.Module):
    def __init__(self, experts: Iterable[nn.Module]) -> None:
        super().__init__()
        self.experts = nn.ModuleList(list(experts))


class L4ExpertBanks(nn.Module):
    """Complete 48-layer L4B/L4C/L4D bank; routing aggregation remains external."""

    def __init__(
        self,
        layout: L4Layout,
        *,
        device: str | torch.device = "meta",
        master_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if master_dtype not in (torch.bfloat16, torch.float32):
            raise L4ModuleError("master_dtype must be bfloat16 or float32")
        self.layout = layout
        self.model = nn.Module()
        self.model.add_module(
            "l4b_rich_club",
            nn.ModuleList([
                _ExpertLayer([
                    DendriticL23Expert(
                        layout.d_model, layout.hidden_dim,
                        layout.excitatory_dim, layout.inhibitory_dim,
                        device=device, master_dtype=master_dtype,
                    )
                    for _ in range(layout.topology.rich_club_shared)
                ])
                for _ in range(layout.n_layers)
            ]),
        )
        self.model.add_module(
            "l4c_fpn_dmn",
            nn.ModuleList([
                _ExpertLayer([
                    DendriticL23Expert(
                        layout.d_model, layout.hidden_dim,
                        layout.excitatory_dim, layout.inhibitory_dim,
                        device=device, master_dtype=master_dtype,
                    )
                    for _ in range(layout.topology.fpn_experts + layout.topology.dmn_experts)
                ])
                for _ in range(layout.n_layers)
            ]),
        )
        self.model.add_module(
            "l4d_periph",
            nn.ModuleList([
                _ExpertLayer([
                    PeripheralSwiGLUExpert(
                        layout.d_model, layout.hidden_dim,
                        layout.excitatory_dim, layout.inhibitory_dim,
                        device=device, master_dtype=master_dtype,
                    )
                    for _ in range(layout.topology.peripheral_experts)
                ])
                for _ in range(layout.n_layers)
            ]),
        )

    def _layer(self, layer_idx: int) -> int:
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int):
            raise L4ModuleError("layer_idx must be an integer")
        if not 0 <= layer_idx < self.layout.n_layers:
            raise L4ModuleError(
                f"layer_idx {layer_idx} is out-of-range for {self.layout.n_layers} L4 layers"
            )
        return layer_idx

    @staticmethod
    def _indices(indices: Iterable[int] | None, count: int, route_name: str) -> tuple[int, ...]:
        if indices is None:
            return tuple(range(count))
        selected = tuple(indices)
        if not selected:
            raise L4ModuleError(f"{route_name} route selection cannot be empty")
        if any(isinstance(index, bool) or not isinstance(index, int) for index in selected):
            raise L4ModuleError(f"{route_name} route indices must be integers")
        if len(selected) != len(set(selected)):
            raise L4ModuleError(f"{route_name} route selection contains duplicate indices")
        invalid = [index for index in selected if index < 0 or index >= count]
        if invalid:
            raise L4ModuleError(
                f"{route_name} route index out-of-range: {invalid[0]} not in [0, {count})"
            )
        return selected

    def run_rich_club(
        self,
        layer_idx: int,
        basal: Tensor,
        apical: Tensor,
        indices: Iterable[int] | None = None,
    ) -> tuple[Tensor, ...]:
        layer = self.model.l4b_rich_club[self._layer(layer_idx)].experts
        selected = self._indices(indices, len(layer), "rich_club")
        return tuple(layer[index](basal, apical) for index in selected)

    def run_fpn(
        self,
        layer_idx: int,
        basal: Tensor,
        apical: Tensor,
        indices: Iterable[int] | None = None,
    ) -> tuple[Tensor, ...]:
        layer = self.model.l4c_fpn_dmn[self._layer(layer_idx)].experts
        count = self.layout.topology.fpn_experts
        selected = self._indices(indices, count, "fpn")
        return tuple(layer[index](basal, apical) for index in selected)

    def run_dmn(
        self,
        layer_idx: int,
        basal: Tensor,
        apical: Tensor,
        indices: Iterable[int] | None = None,
    ) -> tuple[Tensor, ...]:
        layer = self.model.l4c_fpn_dmn[self._layer(layer_idx)].experts
        fpn_count = self.layout.topology.fpn_experts
        dmn_count = self.layout.topology.dmn_experts
        selected = self._indices(indices, dmn_count, "dmn")
        return tuple(layer[fpn_count + index](basal, apical) for index in selected)

    def run_peripheral(
        self,
        layer_idx: int,
        inputs: Tensor,
        indices: Iterable[int] | None = None,
    ) -> tuple[Tensor, ...]:
        layer = self.model.l4d_periph[self._layer(layer_idx)].experts
        selected = self._indices(indices, len(layer), "peripheral")
        return tuple(layer[index](inputs) for index in selected)

    def calibrate_spectral_guards(
        self,
        *,
        seed: int = 0,
        n_iters: int = 12,
        max_experts: int | None = None,
    ) -> dict[str, Any]:
        """Calibrate Dale buffers after weights are loaded; can be bounded for staged rollout."""
        if max_experts is not None and (
            isinstance(max_experts, bool) or not isinstance(max_experts, int) or max_experts <= 0
        ):
            raise L4ModuleError("max_experts must be a positive integer or None")
        report: list[dict[str, Any]] = []
        processed = 0
        for bank_name in ("l4b_rich_club", "l4c_fpn_dmn", "l4d_periph"):
            bank = getattr(self.model, bank_name)
            for layer_idx, layer in enumerate(bank):
                for expert_idx, expert in enumerate(layer.experts):
                    projection = expert.w_soma_dale if hasattr(expert, "w_soma_dale") else expert.w2_Dale
                    effective_rho = projection.calibrate_spectral_guard(
                        seed=seed + processed, n_iters=n_iters
                    )
                    report.append({
                        "bank": bank_name,
                        "layer": layer_idx,
                        "expert": expert_idx,
                        "target_rho": projection.target_rho,
                        "effective_rho": effective_rho,
                    })
                    processed += 1
                    if max_experts is not None and processed >= max_experts:
                        return {
                            "calibrated_experts": processed,
                            "total_experts": (
                                self.layout.n_layers
                                * (
                                    self.layout.topology.rich_club_shared
                                    + self.layout.topology.fpn_experts
                                    + self.layout.topology.dmn_experts
                                    + self.layout.topology.peripheral_experts
                                )
                            ),
                            "complete": False,
                            "results": report,
                        }
        return {
            "calibrated_experts": processed,
            "total_experts": processed,
            "complete": True,
            "results": report,
        }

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
            raise L4ModuleError(
                f"state_dict/layout key mismatch; missing={missing[:5]}, extra={extra[:5]}"
            )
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
    """Construct the complete L4 state layout without allocating full OX-Ultra weights."""
    return L4ExpertBanks(layout, device=device, master_dtype=master_dtype)

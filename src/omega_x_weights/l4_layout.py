"""Exact OX-Ultra L4 tensor map derived from the PDF's integer budgets.

This module defines an initialization layout, not trained model weights.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any


class TensorLayoutError(ValueError):
    """Raised when source architecture and parameter budgets disagree."""


@dataclass(frozen=True, slots=True)
class TensorSpec:
    name: str
    module: str
    shape: tuple[int, ...]
    dtype: str
    initializer: str
    signed_dale: bool
    inference_policy: str
    counts_parameters: bool = True
    initializer_fan_in: int | None = None
    initializer_mean: float | None = None
    initializer_std: float | None = None

    @property
    def numel(self) -> int:
        result = 1
        for dim in self.shape:
            result *= dim
        return result

    @property
    def nbytes(self) -> int:
        return self.numel * {"BF16": 2, "F32": 4}[self.dtype]

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["shape"] = list(self.shape)
        value["numel"] = self.numel
        value["nbytes"] = self.nbytes
        return value


@dataclass(frozen=True, slots=True)
class L4Topology:
    rich_club_shared: int = 4
    fpn_experts: int = 18
    dmn_experts: int = 18
    peripheral_experts: int = 24


@dataclass(frozen=True, slots=True)
class L4Layout:
    d_model: int
    n_layers: int
    hidden_dim: int
    excitatory_dim: int
    inhibitory_dim: int
    topology: L4Topology
    tensors: tuple[TensorSpec, ...]
    module_parameter_counts: dict[str, int]

    @property
    def total_parameters(self) -> int:
        return sum(self.module_parameter_counts.values())

    @property
    def total_bytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.tensors)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0.0",
            "source_kind": "DERIVED_FROM_PDF_INTEGER_BUDGETS",
            "checkpoint_state": "LAYOUT_ONLY_NO_TRAINED_WEIGHTS",
            "model_variant": "OX-Ultra-NSFW",
            "scope": [
                "L4B_RichClub_L23",
                "L4C_FPN_DMN_L23",
                "L4D_Periph_SwiGLU",
            ],
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "expert_hidden_dim": self.hidden_dim,
            "expert_expansion_ratio": self.hidden_dim / self.d_model,
            "dale_excitatory_dim": self.excitatory_dim,
            "dale_inhibitory_dim": self.inhibitory_dim,
            "topology": asdict(self.topology),
            "module_parameter_counts": self.module_parameter_counts,
            "total_parameters": self.total_parameters,
            "raw_initialization_bytes": self.total_bytes,
            "raw_initialization_gib": self.total_bytes / (1024 ** 3),
            "tensor_count": len(self.tensors),
            "parameter_tensor_count": sum(1 for tensor in self.tensors if tensor.counts_parameters),
            "buffer_tensor_count": sum(1 for tensor in self.tensors if not tensor.counts_parameters),
            "tensors": [tensor.as_dict() for tensor in self.tensors],
        }


def _integer(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise TensorLayoutError(f"{field} must be a positive integer")
    return value


def _budgets(manifest: dict[str, Any]) -> dict[str, int]:
    rows = manifest.get("modules")
    if not isinstance(rows, list):
        raise TensorLayoutError("manifest.modules must be a list")
    result: dict[str, int] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise TensorLayoutError("every module row must be an object")
        name = row.get("name")
        count = _integer(row.get("parameters"), f"{name}.parameters")
        if not isinstance(name, str) or not name or name in result:
            raise TensorLayoutError("module names must be non-empty and unique")
        result[name] = count
    return result


def _dale_tensors(prefix: str, module: str, d_model: int, n_e: int, n_i: int) -> list[TensorSpec]:
    policy = "BIOMIX47_LOG26_OR_APPROVED_FP8"
    return [
        TensorSpec(
            f"{prefix}.log_w_e", module, (d_model, n_e), "F32", "dale_log_exc",
            True, policy, initializer_mean=0.0, initializer_std=0.9355,
        ),
        TensorSpec(
            f"{prefix}.log_w_i", module, (d_model, n_i), "F32", "dale_log_inh",
            True, policy, initializer_mean=math.log(n_e / max(1, n_i)), initializer_std=0.9355,
        ),
        TensorSpec(f"{prefix}.scale_guard", module, (), "F32", "constant_1", False, "FP32", False),
    ]


def _l23_expert(prefix: str, module: str, d_model: int, hidden: int,
                n_e: int, n_i: int) -> list[TensorSpec]:
    values = [
        TensorSpec(f"{prefix}.w_basal.weight", module, (hidden, d_model), "BF16", "normal_fan_in", False, "FP8_OR_BF16_VALIDATED", initializer_fan_in=d_model),
        TensorSpec(f"{prefix}.w_apical.weight", module, (hidden, d_model), "BF16", "normal_fan_in", False, "FP8_OR_BF16_VALIDATED", initializer_fan_in=d_model),
        TensorSpec(f"{prefix}.raw_theta", module, (hidden,), "F32", "constant_0_95", False, "FP32"),
        TensorSpec(f"{prefix}.raw_width", module, (hidden,), "F32", "constant_minus_0_20", False, "FP32"),
        TensorSpec(f"{prefix}.gamma_aa", module, (hidden,), "F32", "constant_0_60", False, "FP32"),
        TensorSpec(f"{prefix}.gamma_dcaap", module, (hidden,), "F32", "constant_0_40", False, "FP32"),
    ]
    values.extend(_dale_tensors(f"{prefix}.w_soma_dale", module, d_model, n_e, n_i))
    return values


def _peripheral_expert(prefix: str, module: str, d_model: int, hidden: int,
                       n_e: int, n_i: int) -> list[TensorSpec]:
    values = [
        TensorSpec(f"{prefix}.w1.weight", module, (hidden, d_model), "BF16", "linear_uniform", False, "TQ2_0_TMAC_ONLY_AFTER_SEPARATE_VALIDATION", initializer_fan_in=d_model),
        TensorSpec(f"{prefix}.w3.weight", module, (hidden, d_model), "BF16", "linear_uniform", False, "TQ2_0_TMAC_ONLY_AFTER_SEPARATE_VALIDATION", initializer_fan_in=d_model),
    ]
    values.extend(_dale_tensors(f"{prefix}.w2_Dale", module, d_model, n_e, n_i))
    return values


def build_l4_layout(manifest: dict[str, Any], topology: L4Topology = L4Topology()) -> L4Layout:
    """Derive the full 48-layer tensor map and prove each integer module budget."""
    if not isinstance(manifest, dict):
        raise TensorLayoutError("manifest root must be an object")
    for key, value in asdict(topology).items():
        _integer(value, f"topology.{key}")
    model = manifest.get("model")
    if not isinstance(model, dict):
        raise TensorLayoutError("manifest.model must be an object")
    d_model = _integer(model.get("d_model"), "model.d_model")
    n_layers = _integer(model.get("layers"), "model.layers")
    ratio = model.get("ffn_mult", model.get("expert_expansion_ratio", 1.5))
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(float(ratio)) or ratio <= 0:
        raise TensorLayoutError("model.ffn_mult must be finite and positive")
    hidden = _integer(int(round(d_model * float(ratio))), "derived expert hidden dimension")
    expected_hidden = model.get("expert_hidden_dim")
    if expected_hidden is not None and _integer(expected_hidden, "model.expert_hidden_dim") != hidden:
        raise TensorLayoutError(
            f"model.expert_hidden_dim={expected_hidden} conflicts with d_model*ffn_mult={hidden}"
        )
    expected_ratio = model.get("expert_expansion_ratio")
    if expected_ratio is not None:
        if isinstance(expected_ratio, bool) or not isinstance(expected_ratio, (int, float)):
            raise TensorLayoutError("model.expert_expansion_ratio must be numeric")
        if not math.isclose(float(expected_ratio), hidden / d_model, rel_tol=0.0, abs_tol=1e-12):
            raise TensorLayoutError("manifest expert_expansion_ratio disagrees with derived L4 shape")

    expected_topology = model.get("expert_topology")
    topology_dict = {
        "rich_club_shared": topology.rich_club_shared,
        "fpn": topology.fpn_experts,
        "dmn": topology.dmn_experts,
        "peripheral": topology.peripheral_experts,
    }
    if expected_topology is not None and expected_topology != topology_dict:
        raise TensorLayoutError("manifest expert_topology disagrees with PDF module table")

    budget = _budgets(manifest)
    modules = (
        "L4B_RichClub_L23",
        "L4C_FPN_DMN_L23",
        "L4D_Periph_SwiGLU",
    )
    if any(name not in budget for name in modules):
        raise TensorLayoutError("manifest is missing an L4 module budget")

    n_e = int(round(0.8 * hidden))
    n_i = hidden - n_e
    tensors: list[TensorSpec] = []
    for layer_index in range(n_layers):
        for index in range(topology.rich_club_shared):
            tensors.extend(_l23_expert(
                f"model.l4b_rich_club.{layer_index}.experts.{index}",
                modules[0], d_model, hidden, n_e, n_i
            ))
        for index in range(topology.fpn_experts + topology.dmn_experts):
            tensors.extend(_l23_expert(
                f"model.l4c_fpn_dmn.{layer_index}.experts.{index}",
                modules[1], d_model, hidden, n_e, n_i
            ))
        for index in range(topology.peripheral_experts):
            tensors.extend(_peripheral_expert(
                f"model.l4d_periph.{layer_index}.experts.{index}",
                modules[2], d_model, hidden, n_e, n_i
            ))

    observed = {name: 0 for name in modules}
    names: set[str] = set()
    for tensor in tensors:
        if tensor.name in names:
            raise TensorLayoutError(f"duplicate tensor name {tensor.name}")
        names.add(tensor.name)
        if tensor.counts_parameters:
            observed[tensor.module] += tensor.numel

    expected_counts = {
        modules[0]: n_layers * topology.rich_club_shared * (3 * d_model * hidden + 4 * hidden),
        modules[1]: n_layers * (topology.fpn_experts + topology.dmn_experts) * (3 * d_model * hidden + 4 * hidden),
        modules[2]: n_layers * topology.peripheral_experts * (3 * d_model * hidden),
    }
    if observed != expected_counts:
        raise TensorLayoutError(f"internal L4 tensor equation mismatch: {observed} != {expected_counts}")
    for name in modules:
        if observed[name] != budget[name]:
            raise TensorLayoutError(
                f"{name}: derived {observed[name]} parameters; manifest requires {budget[name]}"
            )

    return L4Layout(
        d_model=d_model,
        n_layers=n_layers,
        hidden_dim=hidden,
        excitatory_dim=n_e,
        inhibitory_dim=n_i,
        topology=topology,
        tensors=tuple(tensors),
        module_parameter_counts=observed,
    )


def load_layout(manifest_path: str | Path, topology: L4Topology = L4Topology()) -> L4Layout:
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        from .manifest import validate_manifest
        validate_manifest(manifest)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise TensorLayoutError(f"cannot load or validate OX manifest: {exc}") from exc
    return build_l4_layout(manifest, topology)


def write_layout(layout: L4Layout, path: str | Path) -> None:
    """Atomically publish a layout map without replacing an existing artifact."""
    destination = Path(path).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing tensor layout: {destination}")
    payload = json.dumps(layout.as_dict(), indent=2, sort_keys=True) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, destination)
        os.unlink(temporary)
        if hasattr(os, "O_DIRECTORY"):
            directory_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise

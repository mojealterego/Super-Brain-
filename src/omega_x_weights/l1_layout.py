"""Exact L1 neuromodulator tensor inventory derived from the OMEGA-X source."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .l4_layout import TensorSpec


class L1LayoutError(ValueError):
    """Raised when the source dimensions or exact L1 parameter budget disagree."""


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise L1LayoutError(f"{field} must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class L1Layout:
    d_model: int
    n_layers: int
    rank: int
    hidden_dim: int
    tensors: tuple[TensorSpec, ...]
    parameter_count: int

    @property
    def total_parameters(self) -> int:
        return sum(item.numel for item in self.tensors if item.counts_parameters)

    @property
    def total_bytes(self) -> int:
        return sum(item.nbytes for item in self.tensors)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0.0",
            "source_kind": "DERIVED_FROM_OMEGA_X_L1_SOURCE_LISTING",
            "model_variant": "OX-Ultra-NSFW",
            "scope": "L1_Neuromod",
            "checkpoint_state": "LAYOUT_ONLY_NO_TRAINED_WEIGHTS",
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "neuromodulator_channels": ["DA", "NE", "ACh", "5-HT"],
            "rank": self.rank,
            "hidden_dim": self.hidden_dim,
            "parameter_count": self.parameter_count,
            "total_parameters": self.total_parameters,
            "raw_initialization_bytes": self.total_bytes,
            "training_dtype": "F32",
            "inference_dtype": "BF16",
            "tensor_count": len(self.tensors),
            "tensors": [item.as_dict() for item in self.tensors],
        }


def build_l1_layout(
    manifest: dict[str, Any],
    rank: int = 16,
) -> L1Layout:
    if not isinstance(manifest, dict):
        raise L1LayoutError("manifest root must be an object")
    rank = _positive_int(rank, "rank")
    model = manifest.get("model")
    if not isinstance(model, dict):
        raise L1LayoutError("manifest.model must be an object")
    d_model = _positive_int(model.get("d_model"), "model.d_model")
    n_layers = _positive_int(model.get("layers"), "model.layers")
    hidden_dim = max(64, d_model // 8)

    modules = manifest.get("modules")
    if not isinstance(modules, list):
        raise L1LayoutError("manifest.modules must be a list")
    matches = [
        item for item in modules
        if isinstance(item, dict) and item.get("name") == "L1_Neuromod"
    ]
    if len(matches) != 1:
        raise L1LayoutError("manifest must contain exactly one L1_Neuromod budget")
    target = _positive_int(matches[0].get("parameters"), "L1_Neuromod.parameters")

    tensors: list[TensorSpec] = []

    def add(
        name: str,
        shape: tuple[int, ...],
        fan_in: int,
    ) -> None:
        tensors.append(
            TensorSpec(
                name=name,
                module="L1_Neuromod",
                shape=shape,
                dtype="F32",
                initializer="linear_uniform",
                signed_dale=False,
                inference_policy="BF16",
                counts_parameters=True,
                initializer_fan_in=fan_in,
            )
        )

    prefix = "model.l1_neuromod"
    add(f"{prefix}.trunk.0.weight", (hidden_dim, d_model + 2), d_model + 2)
    add(f"{prefix}.trunk.0.bias", (hidden_dim,), d_model + 2)
    add(f"{prefix}.trunk.2.weight", (4, hidden_dim), hidden_dim)
    add(f"{prefix}.trunk.2.bias", (4,), hidden_dim)

    for layer in range(n_layers):
        add(f"{prefix}.a_film.{layer}.weight", (rank, d_model), d_model)
        add(f"{prefix}.b_film.{layer}.weight", (d_model, rank), rank)
        add(f"{prefix}.g_film.{layer}.weight", (rank, 4), 4)

    names = [item.name for item in tensors]
    if len(names) != len(set(names)):
        raise L1LayoutError("L1 tensor names are not unique")
    observed = sum(item.numel for item in tensors)
    expected = (
        hidden_dim * (d_model + 2)
        + hidden_dim
        + 4 * hidden_dim
        + 4
        + n_layers * rank * (2 * d_model + 4)
    )
    if observed != expected:
        raise L1LayoutError(
            f"internal L1 parameter equation mismatch: tensors={observed}, equation={expected}"
        )
    if observed != target:
        raise L1LayoutError(
            f"L1_Neuromod: derived {observed} parameters; manifest requires {target}"
        )
    layout = L1Layout(
        d_model=d_model,
        n_layers=n_layers,
        rank=rank,
        hidden_dim=hidden_dim,
        tensors=tuple(tensors),
        parameter_count=observed,
    )
    if len(layout.tensors) != 4 + 3 * n_layers:
        raise L1LayoutError("L1 tensor count does not match trunk plus per-layer FiLM inventory")
    return layout


def load_l1_layout(
    manifest_path: str | Path,
    rank: int = 16,
) -> L1Layout:
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        from .manifest import validate_manifest
        validate_manifest(manifest)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise L1LayoutError(f"cannot load or validate OX manifest: {exc}") from exc
    return build_l1_layout(manifest, rank=rank)


def write_l1_layout(layout: L1Layout, path: str | Path) -> None:
    destination = Path(path).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to overwrite L1 tensor layout: {destination}")
    payload = json.dumps(layout.as_dict(), indent=2, sort_keys=True) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, destination)
        temporary.unlink()
        if hasattr(os, "O_DIRECTORY"):
            directory_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except Exception:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise

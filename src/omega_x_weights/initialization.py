"""Deterministic block-wise initialization for PDF-derived OMEGA-X tensors.

Generated values are reproducible initial weights, never pretrained weights.
"""
from __future__ import annotations

import hashlib
import math
from typing import Iterator

import numpy as np

from .l4_layout import TensorSpec


class InitializationError(ValueError):
    """Invalid or unsupported tensor initialization request."""


def tensor_seed(root_seed: int, tensor_name: str) -> int:
    if isinstance(root_seed, bool) or not isinstance(root_seed, int) or root_seed < 0:
        raise InitializationError("root_seed must be a non-negative integer")
    if not isinstance(tensor_name, str) or not tensor_name or "\x00" in tensor_name:
        raise InitializationError("tensor_name must be a non-empty safe string")
    digest = hashlib.sha256(f"omega-x-init-v1\0{root_seed}\0{tensor_name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def _values(spec: TensorSpec, rng: np.random.Generator, count: int) -> np.ndarray:
    if spec.initializer in {"kaiming_normal", "normal_fan_in"}:
        fan_in = spec.initializer_fan_in
        if fan_in is None:
            if not spec.shape:
                raise InitializationError(f"{spec.name}: normal initializer requires initializer_fan_in")
            fan_in = spec.shape[-1]
        if isinstance(fan_in, bool) or not isinstance(fan_in, int) or fan_in <= 0:
            raise InitializationError(f"{spec.name}: initializer_fan_in must be positive")
        default_std = math.sqrt(2.0 / fan_in) if spec.initializer == "kaiming_normal" else 1.0 / math.sqrt(fan_in)
        mean = 0.0 if spec.initializer_mean is None else spec.initializer_mean
        std = default_std if spec.initializer_std is None else spec.initializer_std
        if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
            raise InitializationError(f"{spec.name}: initializer mean/std must be finite and std positive")
        return rng.normal(mean, std, size=count).astype(np.float32)
    if spec.initializer == "linear_uniform":
        fan_in = spec.initializer_fan_in
        if fan_in is None:
            if not spec.shape:
                raise InitializationError(f"{spec.name}: linear_uniform requires initializer_fan_in")
            fan_in = spec.shape[-1]
        if isinstance(fan_in, bool) or not isinstance(fan_in, int) or fan_in <= 0:
            raise InitializationError(f"{spec.name}: initializer_fan_in must be positive")
        bound = 1.0 / math.sqrt(fan_in)
        return rng.uniform(-bound, bound, size=count).astype(np.float32)
    if spec.initializer in {"dale_log_exc", "dale_log_inh"}:
        mean = 0.0 if spec.initializer_mean is None else spec.initializer_mean
        std = 0.9355 if spec.initializer_std is None else spec.initializer_std
        if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
            raise InitializationError(f"{spec.name}: Dale initializer mean/std must be finite and std positive")
        return rng.normal(mean, std, size=count).astype(np.float32)
    constants = {
        "constant_0_95": 0.95,
        "constant_minus_0_20": -0.20,
        "constant_0_60": 0.60,
        "constant_0_40": 0.40,
        "constant_1": 1.0,
    }
    if spec.initializer in constants:
        return np.full(count, constants[spec.initializer], dtype=np.float32)
    raise InitializationError(f"unsupported initializer: {spec.initializer}")


def _bf16_bytes(values: np.ndarray) -> bytes:
    fp32 = np.asarray(values, dtype=np.float32)
    bits = fp32.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (rounded >> np.uint32(16)).astype("<u2", copy=False).tobytes(order="C")


def iter_tensor_bytes(
    spec: TensorSpec, root_seed: int, block_elements: int = 1_048_576
) -> Iterator[bytes]:
    """Yield contiguous initialized tensor bytes without materializing the full tensor."""
    if isinstance(block_elements, bool) or not isinstance(block_elements, int) or block_elements <= 0:
        raise InitializationError("block_elements must be a positive integer")
    rng = np.random.default_rng(tensor_seed(root_seed, spec.name))
    remaining = spec.numel
    while remaining:
        count = min(remaining, block_elements)
        values = _values(spec, rng, count)
        if not np.isfinite(values).all():
            raise InitializationError(f"{spec.name}: initializer generated non-finite values")
        if spec.dtype == "F32":
            yield values.astype("<f4", copy=False).tobytes(order="C")
        elif spec.dtype == "BF16":
            yield _bf16_bytes(values)
        else:
            raise InitializationError(f"{spec.name}: unsupported initializer dtype {spec.dtype}")
        remaining -= count

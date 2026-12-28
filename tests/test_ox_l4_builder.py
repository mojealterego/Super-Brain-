from __future__ import annotations

import json
from pathlib import Path
import struct

import pytest

from omega_x_weights.initialization import iter_tensor_bytes, tensor_seed
from omega_x_weights.l4_layout import TensorSpec
from omega_x_weights.streaming_safetensors import SafetensorsWriteError, write_safetensors
from omega_x_weights.safetensors import inspect_safetensors
from scripts.build_ox_l4_checkpoint import BuildBlocked, disk_preflight, plan_shards


def small_tensor(name: str, n: int, dtype: str = "F32") -> TensorSpec:
    return TensorSpec(name, "test", (n,), dtype, "constant_0_95", False, "FP32")


def test_tensor_seed_is_stable_and_namespaced() -> None:
    assert tensor_seed(7, "weight") == tensor_seed(7, "weight")
    assert tensor_seed(7, "weight") != tensor_seed(7, "bias")


def test_initializer_stream_has_exact_bytes_and_repeats() -> None:
    spec = small_tensor("constant", 11)
    first = b"".join(iter_tensor_bytes(spec, 99, block_elements=4))
    second = b"".join(iter_tensor_bytes(spec, 99, block_elements=4))
    assert first == second
    assert len(first) == 44


def test_bf16_initializer_stream_has_exact_length() -> None:
    spec = small_tensor("bf16", 9, "BF16")
    data = b"".join(iter_tensor_bytes(spec, 17, block_elements=3))
    assert len(data) == 18


def test_safetensors_header_offsets_and_atomic_no_overwrite(tmp_path: Path) -> None:
    target = tmp_path / "weights.safetensors"
    report = write_safetensors(
        target,
        [small_tensor("a", 3), small_tensor("b", 2, "BF16")],
        root_seed=123,
    )
    raw = target.read_bytes()
    header_size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + header_size])
    assert report["tensor_count"] == 2
    assert header["a"]["data_offsets"] == [0, 12]
    assert header["b"]["data_offsets"] == [12, 16]
    assert len(raw) >= 8 + header_size + 16

    inspection = inspect_safetensors(target)
    assert inspection["sha256"] == report["sha256"]
    assert inspection["tensor_count"] == 2
    assert inspection["status"] == "HEADER_VALIDATED_ONLY"
    with pytest.raises(FileExistsError):
        write_safetensors(target, [small_tensor("a", 1)], root_seed=1)


def test_safetensors_rejects_duplicate_names(tmp_path: Path) -> None:
    with pytest.raises(SafetensorsWriteError, match="duplicate"):
        write_safetensors(
            tmp_path / "bad.safetensors",
            [small_tensor("x", 2), small_tensor("x", 2)],
            root_seed=1,
        )


def test_shard_planner_never_splits_tensors() -> None:
    specs = [small_tensor("a", 2), small_tensor("b", 2), small_tensor("c", 1)]
    shards = plan_shards(specs, max_shard_bytes=16)
    assert [[item.name for item in shard] for shard in shards] == [["a", "b"], ["c"]]
    with pytest.raises(BuildBlocked, match="exceeds shard limit"):
        plan_shards([small_tensor("large", 6)], max_shard_bytes=16)


def test_disk_preflight_keeps_reserve() -> None:
    result = disk_preflight(1000, 1099, 100)
    assert result["needed_free_bytes"] == 1100
    assert result["sufficient"] is False
    assert disk_preflight(1000, 2000, 100)["sufficient"] is True


def test_linear_uniform_initializer_uses_explicit_fan_in_bound() -> None:
    spec = TensorSpec(
        name="bias",
        module="test",
        shape=(8,),
        dtype="F32",
        initializer="linear_uniform",
        signed_dale=False,
        inference_policy="FP32",
        initializer_fan_in=16,
    )
    values = struct.unpack("<8f", b"".join(iter_tensor_bytes(spec, 21, block_elements=3)))
    assert all(-0.25 <= value <= 0.25 for value in values)

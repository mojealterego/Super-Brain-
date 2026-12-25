from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import pytest

from omega_x_weights.safetensors import CheckpointError, inspect_checkpoint, inspect_safetensors


def _write_safetensors(path: Path, header: dict, data: bytes = b"\x00\x00\x80?\x00\x00\x00@") -> None:
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


def test_inspects_valid_safetensors_and_hashes_entire_file(tmp_path: Path) -> None:
    path = tmp_path / "weights.safetensors"
    _write_safetensors(path, {"weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}})
    result = inspect_safetensors(path)
    assert result["status"] == "HEADER_VALIDATED_ONLY"
    assert result["tensor_count"] == 1
    assert result["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_rejects_tensor_byte_count_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "bad.safetensors"
    _write_safetensors(path, {"weight": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}})
    with pytest.raises(CheckpointError, match="byte length mismatch"):
        inspect_safetensors(path)


def test_rejects_overlapping_or_gapped_offsets(tmp_path: Path) -> None:
    path = tmp_path / "bad.safetensors"
    _write_safetensors(
        path,
        {
            "first": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "second": {"dtype": "F32", "shape": [1], "data_offsets": [2, 6]},
        },
    )
    with pytest.raises(CheckpointError, match="gap or overlap"):
        inspect_safetensors(path)


def test_rejects_invalid_prefix(tmp_path: Path) -> None:
    path = tmp_path / "bad.safetensors"
    path.write_bytes(b"short")
    with pytest.raises(CheckpointError):
        inspect_safetensors(path)


def test_rejects_symlink_checkpoint(tmp_path: Path) -> None:
    original = tmp_path / "real.safetensors"
    _write_safetensors(original, {"weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}})
    link = tmp_path / "link.safetensors"
    link.symlink_to(original)
    with pytest.raises(CheckpointError, match="regular file"):
        inspect_safetensors(link)


def test_rejects_duplicate_shard_paths(tmp_path: Path) -> None:
    path = tmp_path / "weights.safetensors"
    _write_safetensors(path, {"weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}})
    with pytest.raises(CheckpointError, match="duplicate shard"):
        inspect_checkpoint(tmp_path, ["weights.safetensors", "weights.safetensors"])


def test_rejects_duplicate_tensor_names_across_shards(tmp_path: Path) -> None:
    header = {"weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}
    _write_safetensors(tmp_path / "a.safetensors", header)
    _write_safetensors(tmp_path / "b.safetensors", header)
    with pytest.raises(CheckpointError, match="duplicate tensor across shards"):
        inspect_checkpoint(tmp_path, ["a.safetensors", "b.safetensors"])


def test_accepts_real_ox_ultra_manifest() -> None:
    from omega_x_weights.manifest import load_manifest

    project_root = Path(__file__).resolve().parents[1]
    manifest = load_manifest(project_root / "configs" / "ox_ultra_tensor_manifest.json")
    assert manifest["totals"]["parameters"] == 240_840_618_962
    assert manifest["totals"]["active_parameters"] == 44_624_169_094

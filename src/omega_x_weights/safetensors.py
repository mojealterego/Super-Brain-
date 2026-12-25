"""Read-only Safetensors header inspection with path and size guards."""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any

MAX_HEADER_BYTES = 64 * 1024 * 1024
MAX_TENSOR_COUNT = 2_000_000


class CheckpointError(ValueError):
    """Raised for malformed or unsafe checkpoint files."""


def _safe_file(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\x00" in relative:
        raise CheckpointError("invalid checkpoint path")
    candidate = (root / relative).resolve(strict=True)
    base = root.resolve(strict=True)
    if candidate != base and base not in candidate.parents:
        raise CheckpointError("checkpoint path escapes root")
    if not candidate.is_file() or candidate.is_symlink():
        raise CheckpointError("checkpoint entry is not a regular file")
    return candidate


def inspect_safetensors(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if file_path.is_symlink() or not file_path.is_file():
        raise CheckpointError("checkpoint must be a regular file")
    digest = hashlib.sha256()
    size = file_path.stat().st_size
    with file_path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise CheckpointError("truncated Safetensors prefix")
        header_size = struct.unpack("<Q", prefix)[0]
        if header_size < 2 or header_size > MAX_HEADER_BYTES or 8 + header_size > size:
            raise CheckpointError("invalid Safetensors header length")
        header_bytes = stream.read(header_size)
        if len(header_bytes) != header_size:
            raise CheckpointError("truncated Safetensors header")
        try:
            header = json.loads(header_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CheckpointError("invalid Safetensors JSON header") from exc
        if not isinstance(header, dict):
            raise CheckpointError("Safetensors header must be an object")
        metadata = header.pop("__metadata__", {})
        if not isinstance(metadata, dict):
            raise CheckpointError("Safetensors metadata must be an object")
        if len(header) > MAX_TENSOR_COUNT:
            raise CheckpointError("tensor count exceeds safety limit")
        data_start = 8 + header_size
        data_size = size - data_start
        ranges: list[tuple[int, int, str]] = []
        for name, item in header.items():
            if not isinstance(name, str) or not name or not isinstance(item, dict):
                raise CheckpointError("invalid tensor entry")
            dtype, shape, offsets = item.get("dtype"), item.get("shape"), item.get("data_offsets")
            if dtype not in {"BOOL", "U8", "I8", "I16", "U16", "I32", "U32", "I64", "U64", "F16", "BF16", "F32", "F64"}:
                raise CheckpointError(f"unsupported dtype for tensor {name}")
            if not isinstance(shape, list) or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in shape):
                raise CheckpointError(f"invalid shape for tensor {name}")
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise CheckpointError(f"invalid offsets for tensor {name}")
            start, end = offsets
            if any(isinstance(v, bool) or not isinstance(v, int) for v in offsets):
                raise CheckpointError(f"non-integer offsets for tensor {name}")
            if start < 0 or end < start or end > data_size:
                raise CheckpointError(f"out-of-range offsets for tensor {name}")
            element_count = 1
            for dimension in shape:
                element_count *= dimension
            item_size = {"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2, "I32": 4, "U32": 4, "I64": 8, "U64": 8, "F16": 2, "BF16": 2, "F32": 4, "F64": 8}[dtype]
            expected_bytes = element_count * item_size
            if end - start != expected_bytes:
                raise CheckpointError(f"tensor byte length mismatch for {name}")
            ranges.append((start, end, name))
        ranges.sort()
        cursor = 0
        for start, end, name in ranges:
            if start != cursor:
                raise CheckpointError(f"gap or overlap before tensor {name}")
            cursor = end
        if cursor != data_size:
            raise CheckpointError("unreferenced tensor data bytes")
        stream.seek(0)
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(file_path),
        "size_bytes": size,
        "sha256": digest.hexdigest(),
        "tensor_count": len(header),
        "tensors": header,
        "metadata": metadata,
        "status": "HEADER_VALIDATED_ONLY",
    }


def inspect_checkpoint(root: str | Path, files: list[str]) -> dict[str, Any]:
    base = Path(root).resolve(strict=True)
    if not isinstance(files, list) or not files:
        raise CheckpointError("at least one checkpoint shard is required")
    if len(set(files)) != len(files):
        raise CheckpointError("duplicate shard path")
    inspected = []
    for relative in files:
        path = _safe_file(base, relative)
        inspected.append(inspect_safetensors(path))
    names: set[str] = set()
    for shard in inspected:
        for name in shard["tensors"]:
            if name in names:
                raise CheckpointError(f"duplicate tensor across shards: {name}")
            names.add(name)
    return {
        "shard_count": len(inspected),
        "tensor_count": len(names),
        "shards": inspected,
        "status": "HEADER_VALIDATED_ONLY",
        "weights_loaded": False,
    }
